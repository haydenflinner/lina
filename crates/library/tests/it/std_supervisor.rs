use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

// ── std::Path (flat in `std`) ────────────────────────────────────────────────

test_run!(
    path_join_slash_operator_and_show,
    r#"{
        use std::Path;
        let a = Path("/usr/local") / "bin" / "mimas";
        let b = Path("/usr/local/") / "bin/";
        let c = Path("/usr/local") / "/etc/hosts";
        let d = Path("/a") / Path("b/c");
        let e = "rel" / Path("sub");
        let shown = f"{a}";
        a.to_string() == "/usr/local/bin/mimas"
            && b.to_string() == "/usr/local/bin"
            && c.to_string() == "/etc/hosts"
            && d.to_string() == "/a/b/c"
            && e.to_string() == "rel/sub"
            && shown == "/usr/local/bin/mimas"
            && a == Path("/usr/local/bin/mimas")
    }"# => "true"
);

test_run!(
    path_pure_methods,
    r#"{
        use std::Path;
        let p = Path("/tmp/work/devnet.mimas");
        let par = p.parent()!;
        let rn = p.with_name("seed.mjs")!;
        let rs = p.with_suffix(".lit")!;
        let stripped = p.with_suffix("")!;
        let rel = p.relative_to(Path("/tmp"))!;
        let rel_str = p.relative_to("/tmp/work")!;
        let dot = Path("/tmp/.seeded");
        par == Path("/tmp/work")
            && p.name() == "devnet.mimas"
            && p.stem() == "devnet"
            && p.suffix() == ".mimas"
            && rn == Path("/tmp/work/seed.mjs")
            && rs == Path("/tmp/work/devnet.lit")
            && stripped == Path("/tmp/work/devnet")
            && p.is_absolute()
            && !Path("relative/file.txt").is_absolute()
            && rel == Path("work/devnet.mimas")
            && rel_str == Path("devnet.mimas")
            && dot.name() == ".seeded"
            && dot.stem() == ".seeded"
            && dot.suffix() == ""
            && Path("/").parent() == null
    }"# => "true"
);

test_run!(
    path_here_falls_back_to_cwd_in_memory,
    r#"{
        use std::Path;
        let h = Path::here();
        let c = Path::cwd()!;
        h == c && h.is_absolute() && h.is_dir()
    }"# => "true"
);

test_run!(
    path_fs_lifecycle_and_flock,
    r#"{
        use std::Path;
        use std::fs::FileLock;
        let dir = Path::mkdtemp("mimas-path-it-")!;
        let sub = dir / "nested" / "dir";
        sub.mkdir()!;
        let f = sub / "hello.txt";
        f.write_text("hi from Path")!;
        let txt = f.read_text()!;
        let canon = (sub / ".." / "dir" / "hello.txt").resolve()!;
        let canon_f = f.resolve()!;
        let entries = sub.list_dir()!;

        // Exclusive flock: a second open of the same file contends. `try_lock_exclusive`
        // gives null for that (`!` would also stop at null, so a raise is caught apart).
        let lf = dir / "devnet.lock";
        let l1 = lf.lock_exclusive()!;
        let lock_err = [""];
        let l2 = lf.try_lock_exclusive() catch |why| { lock_err[0] = f"{why}"; null };
        let l2_busy = lf.lock_exclusive() absolve |err| {
            let _ = err;
            FileLock { id = -1 }
        };
        let contended = l2 == null && lock_err[0] == "" && l2_busy.id == -1;
        l1.unlock();
        let l3 = lf.lock_exclusive()!;
        let reacquired = l3.id > 0;
        l3.unlock();

        let ok = dir.is_dir()
            && f.exists()
            && f.is_file()
            && !f.is_dir()
            && txt == "hi from Path"
            && canon == canon_f
            && entries.len() == 1
            && contended
            && reacquired;
        dir.remove()!;
        ok && !dir.exists()
    }"# => "true"
);

test_run!(
    fs_realpath_mkdtemp_lock_exclusive,
    r#"{
        use std::fs;
        let d = fs::mkdtemp("mimas-fs-it-")!;
        let r = fs::realpath(d)!;
        let l1 = fs::lock_exclusive(d + "/k.lock")!;
        let lock_err = [""];
        let l2 = fs::try_lock_exclusive(d + "/k.lock") catch |why| { lock_err[0] = f"{why}"; null };
        let ok = fs::is_dir(r) && l1.id > 0 && l2 == null && lock_err[0] == "";
        l1.unlock();
        fs::remove_dir(d)!;
        ok
    }"# => "true"
);

test_run!(
    fs_try_lock_shared_and_exclusive_exclude_each_other,
    r#"{
        use std::fs;
        let d = fs::mkdtemp("mimas-fs-it-")!;
        let k = d + "/k.lock";
        // null means another holder has the lock; a raise is an error and fails the test.
        let errs = [""];
        let s1 = fs::try_lock_shared(k) catch |why| { errs[0] = errs[0] + f"{why} "; null };
        let s2 = fs::try_lock_shared(k) catch |why| { errs[0] = errs[0] + f"{why} "; null };
        let ex_while_shared = fs::try_lock_exclusive(k) catch |why| { errs[0] = errs[0] + f"{why} "; null };
        let both_shared = s1 != null && s2 != null && ex_while_shared == null;
        s1!.unlock();
        let ex_while_one_shared = fs::try_lock_exclusive(k) catch |why| { errs[0] = errs[0] + f"{why} "; null };
        s2!.unlock();
        let ex = fs::try_lock_exclusive(k) catch |why| { errs[0] = errs[0] + f"{why} "; null };
        let sh_while_ex = fs::try_lock_shared(k) catch |why| { errs[0] = errs[0] + f"{why} "; null };
        let ok = both_shared && ex_while_one_shared == null && ex != null && sh_while_ex == null && errs[0] == "";
        ex!.unlock();
        fs::remove(k)!;
        fs::remove_dir(d)!;
        ok
    }"# => "true"
);

test_run!(
    fs_try_lock_raises_when_the_lock_cannot_be_taken,
    r#"{
        use std::fs;
        let d = fs::mkdtemp("mimas-fs-it-")!;
        let missing = d + "/no-such-dir/k.lock";
        let ex_err = "";
        let sh_err = "";
        let ex = fs::try_lock_exclusive(missing) catch |why| { ex_err = f"{why}"; null };
        let sh = fs::try_lock_shared(missing) catch |why| { sh_err = f"{why}"; null };
        fs::remove_dir(d)!;
        ex == null && sh == null && ex_err.contains("open lock file") && sh_err.contains("open lock file")
    }"# => "true"
);

#[test]
fn path_here_resolves_canonical_script_directory_from_file() {
    let dir = std::env::temp_dir().join(format!(
        "mimas-here-file-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script_path = dir.join("check_here.mimas");
    std::fs::write(
        &script_path,
        r#"
use std::Path;
let p = Path::here();
print(p);
"#,
    )
    .unwrap();

    let expected = std::fs::canonicalize(&dir)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let src = std::fs::read_to_string(&script_path).unwrap();

    let mut vm = vm::Vm::new();
    let lib = vm.install_library(library::std);
    let loaded = solve::load_files([(script_path.to_str().unwrap(), src.as_str())], &lib);
    assert!(loaded.errors.is_empty(), "solve errors: {:?}", loaded.errors);
    let stmts: Vec<_> = loaded
        .shipped_asts
        .iter()
        .cloned()
        .chain(loaded.asts.into_iter())
        .flat_map(parse::Ast::unpack)
        .collect();
    let intrinsics: std::collections::HashMap<_, _> =
        lib.intrinsics().iter().map(|(a, b)| (*a, *b)).collect();
    let resolutions = solve::Resolutions::from(loaded.solver);
    let mut ir = compile::Ir::new(resolutions, intrinsics);
    ir.lower(&stmts);
    let program = compile::Compiler::new().compile(&mut ir);
    let buf = std::rc::Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
    let buf2 = buf.clone();
    vm.fixture::<vm::fixtures::Out>()
        .set(move |line| buf2.borrow_mut().push(line.to_string()));
    vm.load_program(program);
    vm.run().expect("run script");
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(buf.borrow().as_slice(), &[expected]);
}

// ── std::time & std::sys ─────────────────────────────────────────────────────

test_run!(
    time_now_sleep_and_utc_iso,
    r#"{
        use std::time;
        use std::regex;
        let t0 = time::now_ms();
        time::sleep_ms(20);
        let t1 = time::now_ms();
        let iso = time::utc_iso();
        let iso_ok = regex::is_match("^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}\\.\\d{3}Z$", iso)!;
        t0 > 1700000000000 && t1 >= t0 + 15 && iso_ok
    }"# => "true"
);

test_run!(
    sys_pid_and_os,
    r#"{
        use std::sys;
        let p = sys::pid();
        let o = sys::os();
        p > 0 && (o == "macos" || o == "linux" || o == "windows" || o.len() > 0)
    }"# => "true"
);

#[cfg(unix)]
#[test]
fn sys_trap_signals_delivers_signal_event_via_poll_events() {
    let src = r#"{
        use std::sys;
        use std::process;
        use std::process::ProcEvent;
        sys::trap_signals(["SIGUSR1"])!;
        let my_pid = sys::pid();
        process::run("kill", ["-USR1", f"{my_pid}"])!;
        let evs = process::poll_events([], 2000);
        let got = "";
        for ev in evs {
            match ev {
                ProcEvent::Signal { name } => { got = name; }
                _ => {}
            }
        }
        got
    }"#;
    let out = crate::test_runner::render("", src);
    assert_eq!(out, r#""SIGUSR1""#);
}

// ── std::net & std::http timeout_ms ──────────────────────────────────────────

#[test]
fn net_free_port_and_tcp_reachable() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind listener");
    let open_port = listener.local_addr().unwrap().port();

    let src = format!(
        r#"{{
            use std::net;
            let fp = net::free_port()!;
            let up = net::tcp_reachable("127.0.0.1", {open_port}, 1000);
            let down = net::tcp_reachable("127.0.0.1", fp, 200);
            fp > 0 && fp <= 65535 && up && !down
        }}"#
    );
    let out = crate::test_runner::render("", &src);
    drop(listener);
    assert_eq!(out, "true");
}

#[cfg(feature = "http")]
#[test]
fn http_timeout_ms_aborts_slow_server_promptly() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind slow server");
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 512];
            let _ = stream.read(&mut buf);
            thread::sleep(Duration::from_millis(1200));
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        }
    });

    // Time the call inside the script: a stopwatch around `render` also
    // counts compiling the snippet, which took over 3 s on a loaded box
    // while the request itself had timed out on time.
    let src = format!(
        r#"{{
            use std::http;
            use std::time;
            let t0 = time::now_ms();
            let res = http::get("http://{addr}/slow", [], 150) absolve |_| (-1, "timed-out");
            let took = time::now_ms() - t0;
            if res.0 == -1 && res.1 == "timed-out" {{ f"timed out after {{took}} ms" }} else {{ f"answered after {{took}} ms" }}
        }}"#
    );
    let out = crate::test_runner::render("", &src);
    let took: u64 = out
        .trim_matches('"')
        .strip_prefix("timed out after ")
        .and_then(|r| r.strip_suffix(" ms"))
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("expected a timeout, got {out:?}"));
    // the server answers at 1200 ms; a timeout well before that is prompt
    assert!(took < 1000, "expected prompt timeout, took {took} ms");
    let _ = server.join();
}

// ── std::process supervisor (`spawn`, `poll_events`, `Child`, `SpawnOpts`) ──

test_run!(
    process_spawn_streaming_stdin_cwd_env_and_poll_events,
    r#"{
        use std::Path;
        use std::process;
        use std::process::ProcEvent;
        use std::process::SpawnOpts;

        let dir = Path::mkdtemp("mimas-proc-it-")!;
        let env_map: {str} = dict::new();
        env_map["MIMAS_SUP_TAG"] = "hello-supervisor";

        let opts = SpawnOpts::new()
            .cwd(dir)
            .env(env_map)
            .stdin("pipe")
            .stdout("pipe")
            .stderr("pipe");
        let ch = process::spawn(
            "sh",
            ["-c", "read line; echo \"out:$MIMAS_SUP_TAG:$line\"; echo \"err:warn\" >&2; pwd"],
            opts,
        )!;
        let pid_ok = ch.pid() > 0;
        ch.write_stdin("ping\n")!;
        ch.close_stdin();

        let outs: [str] = [];
        let errs: [str] = [];
        let done = false;
        let exit_code = -1;
        while !done {
            for ev in process::poll_events([ch], 2000) {
                match ev {
                    ProcEvent::Stdout { id, line } => {
                        if id == ch.id { outs.push(line); }
                    }
                    ProcEvent::Stderr { id, line } => {
                        if id == ch.id { errs.push(line); }
                    }
                    ProcEvent::Exited { id, code, signal } => {
                        if id == ch.id {
                            done = true;
                            exit_code = code ?? -1;
                        }
                    }
                    ProcEvent::Signal { name: _ } => {}
                }
            }
        }
        let canon_dir = dir.resolve()!.to_string();
        let st = ch.try_wait();
        dir.remove()!;
        pid_ok
            && exit_code == 0
            && st != null
            && st.code == 0
            && outs.len() == 2
            && outs[0] == "out:hello-supervisor:ping"
            && outs[1] == canon_dir
            && errs.len() == 1
            && errs[0] == "err:warn"
    }"# => "true"
);

test_run!(
    process_spawn_kill_and_multiplex_preserves_buffered_events,
    r#"{
        use std::process;
        use std::process::ProcEvent;
        use std::process::SpawnOpts;

        let c1 = process::spawn("sh", ["-c", "echo from-c1; sleep 30"], SpawnOpts::new())!;
        let c2 = process::spawn("sh", ["-c", "echo from-c2"], SpawnOpts::new())!;

        // Poll ONLY c2 first; c1's stdout must stay buffered and arrive later.
        let c2_out = "";
        let c2_done = false;
        while !c2_done {
            for ev in process::poll_events([c2], 2000) {
                match ev {
                    ProcEvent::Stdout { id, line } => {
                        if id == c2.id { c2_out = line; }
                    }
                    ProcEvent::Exited { id, code: _, signal: _ } => {
                        if id == c2.id { c2_done = true; }
                    }
                    _ => {}
                }
            }
        }

        // Now collect c1's stdout and then kill it with SIGKILL.
        let c1_out = "";
        let c1_sig = "";
        let killed = false;
        let c1_done = false;
        while !c1_done {
            for ev in process::poll_events([c1], 2000) {
                match ev {
                    ProcEvent::Stdout { id, line } => {
                        if id == c1.id {
                            c1_out = line;
                            if !killed {
                                c1.kill("SIGKILL")!;
                                killed = true;
                            }
                        }
                    }
                    ProcEvent::Exited { id, code: _, signal } => {
                        if id == c1.id {
                            c1_sig = signal ?? "";
                            c1_done = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        c2_out == "from-c2" && c1_out == "from-c1" && c1_sig == "SIGKILL"
    }"# => "true"
);

test_run!(
    process_run_with_opts_cwd_and_env,
    r#"{
        use std::Path;
        use std::process;
        use std::process::SpawnOpts;

        let d = Path::mkdtemp("mimas-run-opts-")!;
        let env_map: {str} = dict::new();
        env_map["MIMAS_RUN_OPT"] = "ok42";
        let out = process::run("sh", ["-c", "printf '%s|%s' \"$MIMAS_RUN_OPT\" \"$(pwd)\""], null, SpawnOpts::new().cwd(d).env(env_map))!;
        let canon = d.resolve()!.to_string();
        d.remove()!;
        out == f"ok42|{canon}"
    }"# => "true"
);

test_run!(
    path_append_copy_stat_base64_sha256_and_pid_helpers,
    r#"{
        use std::Path;
        use std::process;
        use std::sys;

        let dir = Path::mkdtemp("mimas-polish-it-")!;
        let f = dir / "data.txt";
        f.write_text("ab")!;
        f.append_text("c")!;
        let dst = dir / "copy.txt";
        f.copy_to(dst)!;
        let sz = dst.size()!;
        let mt = dst.mtime_ms()!;
        let b64 = dst.read_base64()!;
        let h = dst.sha256()!;
        let self_alive = process::pid_alive(sys::pid());
        let dead_alive = process::pid_alive(999999);
        let envs = sys::envs();
        let has_env = envs.len() > 0;
        dir.remove()!;
        sz == 3
            && mt > 1700000000000
            && b64 == "YWJj"
            && h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            && self_alive
            && !dead_alive
            && has_env
    }"# => "true"
);

test_run!(
    process_pid_alive_child_lifecycle,
    r#"{
        use std::process;
        use std::process::SpawnOpts;
        use std::sys;

        let self_ok = process::pid_alive(sys::pid());
        let zero_ok = !process::pid_alive(0);
        let neg_ok = !process::pid_alive(-1);
        let bogus_ok = !process::pid_alive(999999997);

        let opts = SpawnOpts::new().stdin("ignore").stdout("ignore").stderr("ignore");
        let ch = if sys::os() == "windows" {
            process::spawn("ping", ["-n", "30", "127.0.0.1"], opts)!
        } else {
            process::spawn("sleep", ["30"], opts)!
        };
        let cpid = ch.pid();
        let while_running = process::pid_alive(cpid);
        if sys::os() == "windows" {
            let _ = process::output("taskkill", ["/F", "/PID", f"{cpid}"]);
        } else {
            let _ = ch.kill("SIGKILL");
        }
        let _ = ch.wait();
        let after_reap = process::pid_alive(cpid);

        self_ok && zero_ok && neg_ok && bogus_ok && while_running && !after_reap
    }"# => "true"
);
