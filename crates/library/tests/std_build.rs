//! Integration tests for `std::build` (Build Systems à la Carte in Lina).

#[test]
fn std_build_graph_schedule_cache_roundtrip_and_zig_eject() {
    let src = r#"
use std::build;

fn main() -> ()! {
    let g = build::new_graph("lib-smoke")?;
    g = build::add_option(g, "mode", "brief", "Output mode")?;
    g = build::add_tool(g, "gen", "Generate summary")?;
    g = build::add_tool(g, "use1", "Consumer 1")?;
    g = build::add_tool(g, "use2", "Consumer 2")?;
    g = build::add_tool(g, "chk", "Check output")?;

    g = build::add_source(g, "s-in", "src/in.txt")?;
    g = build::add_source(g, "s-leaf", "src/leaf.txt")?;

    g = build::add_run(
        g, "gen-step", "Gen", "gen",
        [
            build::ArgPart::Input { artifact_id = "s-in" },
            build::ArgPart::Option { name = "mode" },
            build::ArgPart::Output { artifact_id = "a-mid" },
        ],
        [("a-mid", "gen/mid.txt")], [], [], [],
    )?;
    g = build::add_run(
        g, "c1-step", "Consumer 1", "use1",
        [
            build::ArgPart::Input { artifact_id = "a-mid" },
            build::ArgPart::Input { artifact_id = "s-leaf" },
            build::ArgPart::Output { artifact_id = "a-c1" },
        ],
        [("a-c1", "gen/c1.txt")], [], [], [],
    )?;
    g = build::add_run(
        g, "c2-step", "Consumer 2", "use2",
        [
            build::ArgPart::Input { artifact_id = "a-mid" },
            build::ArgPart::Output { artifact_id = "a-c2" },
        ],
        [("a-c2", "gen/c2.txt")], [], [], [],
    )?;
    g = build::add_check(
        g, "chk-step", "Check", "chk",
        [build::ArgPart::Input { artifact_id = "a-c1" }],
        ("a-chk", "gen/chk.ok"), [], [], [],
    )?;
    g = build::add_install(g, "inst-1", "Install 1", "a-c1", "o-1", "out/c1.txt", ["chk-step"])?;
    g = build::add_install(g, "inst-2", "Install 2", "a-c2", "o-2", "out/c2.txt", [])?;
    g = build::set_default_targets(g, ["inst-1", "inst-2", "chk-step"])?;

    // Canonical serialization & untrusted import roundtrip.
    let canon = build::to_canonical_json(g)?;
    let g2 = build::from_project_json(canon)?;
    check build::to_canonical_json(g2)? == canon;

    // Both schedulers agree on validity.
    let p_lex = build::schedule(g2, [], build::SchedulePolicy::TopoLex)?;
    let p_dfs = build::schedule(g2, [], build::SchedulePolicy::DemandDfs)?;
    check p_lex.order.len() == 6;
    check p_dfs.order.len() == 6;

    // Pure in-memory execution: clean, warm (0 runs), leaf edit (minimal), undo (0 runs).
    let bindings: {build::ToolBinding} = dict::new();
    bindings["gen"] = build::bind_tool("gen", "mock-gen", [], [])?;
    bindings["use1"] = build::bind_tool("use1", "mock-use1", [], [])?;
    bindings["use2"] = build::bind_tool("use2", "mock-use2", [], [])?;
    bindings["chk"] = build::bind_tool("chk", "mock-chk", [], [])?;

    let files: {str} = dict::new();
    files["src/in.txt"] = "hello";
    files["src/leaf.txt"] = "v1";
    let store = build::new_trace_store();

    let runner = |b: build::ToolBinding, argv: [str], fs_map: {str}| -> build::MemCmdResult {
        let written: {str} = dict::new();
        if b.name == "gen" {
            written[argv[2]] = fs_map[argv[0]]! + "|" + argv[1];
            return build::MemCmdResult { exit_code = 0, stdout = "", stderr = "", written_files = written };
        }
        if b.name == "use1" {
            written[argv[2]] = fs_map[argv[0]]! + "+" + fs_map[argv[1]]!;
            return build::MemCmdResult { exit_code = 0, stdout = "", stderr = "", written_files = written };
        }
        if b.name == "use2" {
            written[argv[1]] = "len:" + f"{fs_map[argv[0]]!.len()}";
            return build::MemCmdResult { exit_code = 0, stdout = "", stderr = "", written_files = written };
        }
        if b.name == "chk" {
            let txt = fs_map[argv[0]]!;
            let bad = txt.contains("BAD");
            return build::MemCmdResult { exit_code = if bad { 1 } else { 0 }, stdout = "ok", stderr = if bad { "bad" } else { "" }, written_files = written };
        }
        build::MemCmdResult { exit_code = 2, stdout = "", stderr = "unknown", written_files = written }
    };

    let r1 = build::execute_memory(g2, [], dict::new(), bindings, build::SchedulePolicy::TopoLex, build::RebuildPolicy::ConstructiveTraces, store, files, runner)?;
    check r1.ok && r1.executed.len() == 6;

    // Warm build: 0 commands run.
    let r2 = build::execute_memory(g2, [], dict::new(), bindings, build::SchedulePolicy::TopoLex, build::RebuildPolicy::ConstructiveTraces, store, files, runner)?;
    check r2.ok && r2.executed.len() == 0 && r2.cached.len() == 6;

    // Leaf edit: only c1-step, chk-step, inst-1 run.
    files["src/leaf.txt"] = "v2";
    let r3 = build::execute_memory(g2, [], dict::new(), bindings, build::SchedulePolicy::TopoLex, build::RebuildPolicy::ConstructiveTraces, store, files, runner)?;
    check r3.ok && r3.executed.len() == 3 && r3.cached.len() == 3 && files["out/c1.txt"]! == "hello|brief+v2";

    // Undo leaf edit: 0 commands run, restored from constructive cache!
    files["src/leaf.txt"] = "v1";
    let r4 = build::execute_memory(g2, [], dict::new(), bindings, build::SchedulePolicy::TopoLex, build::RebuildPolicy::ConstructiveTraces, store, files, runner)?;
    check r4.ok && r4.executed.len() == 0 && r4.restored.len() == 3 && files["out/c1.txt"]! == "hello|brief+v1";

    // Standalone Zig 0.16 build.zig ejection.
    let zig_src = build::eject_zig(g2)?;
    check zig_src.contains("pub fn build(b: *std.Build) void");
    check zig_src.contains("addOutputFileArg");
    check zig_src.contains("addInstallFile");
    check zig_src.contains("captureStdOut");
}

main()!;
"#;

    vm::Vm::execute(src, library::std).expect("std::build integration test must pass");
}

#[test]
fn std_build_pure_api_runs_in_sealed_vm() {
    let src = r#"
use std::build;

let g = build::new_graph("sealed-smoke")!;
let g = build::add_tool(g, "t", "tool")!;
let g = build::add_source(g, "s", "src/a.txt")!;
let g = build::add_run(g, "r", "Run", "t", [build::ArgPart::Input { artifact_id = "s" }, build::ArgPart::Output { artifact_id = "o" }], [("o", "gen/o.txt")], [], [], [])!;
let g = build::set_default_targets(g, ["r"])!;
let canon = build::to_canonical_json(g)!;
let g2 = build::from_project_json(canon)!;
let zig = build::eject_zig(g2)!;
check build::to_canonical_json(g2)! == canon;
check zig.contains("addOutputFileArg");
"#;

    let mut denied = Vec::new();
    let mut vm = vm::Vm::compile(src, |api| {
        let allow = library::std_sealed(api);
        denied = allow.denied(&api.library);
    })
    .expect("std::build should compile in sealed VM");
    vm.seal(denied);
    vm.run().expect("std::build pure API should execute cleanly under sealed VM");
}

#[test]
fn std_build_streaming_path_sha256_and_host_read_metrics() {
    let src = r#"
use std::Path;
use std::build;
use std::crypto;
use std::fs;

fn main() -> ()! {
    let scratch = fs::mkdtemp("std-build-rust-it-")?;
    let ws = f"{scratch}/ws";
    let cache = f"{scratch}/cache";
    fs::make_dir(f"{ws}/src")?;

    // 1. Streaming Path::sha256 parity across empty, small, and multi-64KiB-chunk files.
    let empty_p = f"{scratch}/empty.bin";
    fs::write(empty_p, "")?;
    check Path::new(empty_p).sha256()? == crypto::sha256("");

    let chunk = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let big = "";
    for _ in 0..3000 { big += chunk; }
    let big_p = f"{scratch}/big.txt";
    fs::write(big_p, big)?;
    check big.len() > 131072;
    check Path::new(big_p).sha256()? == crypto::sha256(big);

    // 2. Host install pipeline: verify warm no-op performs zero repeated reads and
    //    same-size tamper is still detected and restored with 1 blob read.
    fs::write(f"{ws}/src/a.txt", "alpha-001")?;
    let g = build::new_graph("install-chain")?;
    g = build::add_source(g, "s-a", "src/a.txt")?;
    g = build::add_install(g, "i1", "Install 1", "s-a", "o1", "gen/o1.txt", [])?;
    g = build::add_install(g, "i2", "Install 2", "o1", "o2", "out/o2.txt", [])?;
    g = build::set_default_targets(g, ["i2"])?;
    g = build::snapshot_sources(g, ws)?;

    let r1 = build::execute_host(
        g, ws, cache, [], dict::new(), dict::new(),
        build::SchedulePolicy::TopoLex, build::RebuildPolicy::ConstructiveTraces, true, dict::new(),
    )?;
    check r1.ok && r1.executed.len() == 2;
    check r1.hash_metrics.report_hashes == 0;

    // Warm no-op: 1 source inventory read + 2 output reads (gen/o1, out/o2) = 3 reads total,
    // 0 input re-reads, 0 report re-reads, 0 blob reads, 4 memo hits!
    let r2 = build::execute_host(
        g, ws, cache, [], dict::new(), dict::new(),
        build::SchedulePolicy::TopoLex, build::RebuildPolicy::ConstructiveTraces, true, dict::new(),
    )?;
    check r2.ok && r2.executed.len() == 0 && r2.cached.len() == 2;
    check r2.hash_metrics.source_inventory_hashes == 1;
    check r2.hash_metrics.input_hashes == 0;
    check r2.hash_metrics.output_hashes == 2;
    check r2.hash_metrics.report_hashes == 0;
    check r2.hash_metrics.blob_hashes == 0;
    check r2.hash_metrics.total_file_reads == 3;
    check r2.hash_metrics.memo_hits == 4;

    // Tamper out/o2.txt with same-length bytes: detected by full SHA-256 and restored
    // from verified blob in 1 blob read (no duplicate restore read).
    fs::write(f"{ws}/out/o2.txt", "TAMPERED!")?;
    let r3 = build::execute_host(
        g, ws, cache, [], dict::new(), dict::new(),
        build::SchedulePolicy::TopoLex, build::RebuildPolicy::ConstructiveTraces, true, dict::new(),
    )?;
    check r3.ok && r3.executed.len() == 0 && r3.cached == ["i1"] && r3.restored == ["i2"];
    check r3.hash_metrics.blob_hashes == 1;
    check r3.hash_metrics.report_hashes == 0;
    check fs::read(f"{ws}/out/o2.txt")? == "alpha-001";

    fs::remove_dir(scratch)?;
}

main()!;
"#;

    vm::Vm::execute(src, library::std)
        .expect("std::build streaming Path::sha256 and host read-metrics test must pass");
}
