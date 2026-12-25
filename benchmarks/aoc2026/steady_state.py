"""Reproducible checked steady-state comparison on the three AoC 2026 scale cases.

Protocol per fresh process (no sleeps, real OS pipe readiness barrier + in-process timer):
1. Read the fixed input file once from disk (SHA-256 verified before and after each day).
2. Execute `warmup` solves and print every answer pair, followed by `WARMUP_DONE`.
   For synchronous JIT this completes compilation and installation before the barrier.
3. Block on `stdin` EOF until the parent has verified every warmup answer line.
4. Parent starts `perf_counter_ns()`, writes `GO\\n`, and closes `stdin`.
5. Child records an in-process start timestamp, executes `measured` solves printing
   every answer pair, records an in-process end timestamp, and prints `ELAPSED_MS=...`.
6. Parent stops `perf_counter_ns()` on the last measured answer line, reads `ELAPSED_MS`,
   checks clean exit, verifies every measured answer line, and for JIT verifies
   `tier-report` (`compiled=1`, `failed=0`, `inert=false`, non-empty `inert_bodies`,
   exact `native_ops` delta).

Usage (run under /tmp/lina-658-660-timing.lock and build-lock):
    python3 -B steady_state.py OLD_CLI TIER_RUNNER ROUNDS OUT_JSONL
"""
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import signal
import statistics
import subprocess as sp
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns as clock

BENCH = Path(__file__).resolve().parent
os.chdir(BENCH)
sys.path.insert(0, str(BENCH))
import measure  # noqa: E402

# (day, solver_name, warmup_solves, measured_solves)
CASES = [
    (1, "shed", 4, 60),
    (2, "waypoints", 4, 80),
    (3, "forest", 2, 16),
]

REPORT_HEAD_RE = re.compile(
    r"tier-report compiled=(\d+) failed=(\d+) requests=(\d+) inflight=(\d+) "
    r"compile_ms=([0-9.]+) interpreted_ops=(\d+) native_ops=(\d+) total_ops=(\d+) "
    r"bodies=\[([^\]]*)\] failures=\[([^\]]*)\] inert=(true|false) "
    r"inert_bodies=\[([^\]]*)\]"
)
BODY_RE = re.compile(
    r'b(\d+)\(name=([^,]+),compile_ms=([0-9.]+),code=(\d+),ops=(\d+),'
    r'native_ops=(\d+),install_ms=([0-9.]+)\)'
)


def parse_report(stderr_text):
    matches = [line for line in stderr_text.splitlines() if line.startswith("tier-report ")]
    if len(matches) != 1:
        raise RuntimeError(f"expected 1 tier-report line, got {len(matches)}: {stderr_text[-800:]}")
    m = REPORT_HEAD_RE.fullmatch(matches[0].strip())
    if not m:
        raise RuntimeError(f"unrecognized tier-report format: {matches[0]}")
    bodies = []
    if m[9]:
        for bm in BODY_RE.finditer(m[9]):
            bodies.append({
                "body": f"b{bm[1]}",
                "name": bm[2],
                "compile_ms": float(bm[3]),
                "code_bytes": int(bm[4]),
                "chunk_ops": int(bm[5]),
                "native_ops": int(bm[6]),
                "install_ms": float(bm[7]),
            })
    return {
        "raw": matches[0].strip(),
        "compiled": int(m[1]),
        "failed": int(m[2]),
        "requests": int(m[3]),
        "inflight": int(m[4]),
        "compile_ms": float(m[5]),
        "interpreted_ops": int(m[6]),
        "native_ops": int(m[7]),
        "total_ops": int(m[8]),
        "bodies": bodies,
        "failures": m[10],
        "inert": m[11] == "true",
        "inert_bodies": [b for b in m[12].split(",") if b],
    }


def make_lina_driver(day, solver, input_path, warmup, measured, flat=False):
    module = f"day{day:02}.lina"
    header = (
        "use std::fs;\n"
        "use std::sys;\n"
        "use std::time;\n"
    )
    if flat:
        header += (BENCH / module).read_text() + "\n"
    else:
        header += f'use "./{module}";\n'
    return (
        header
        + f'let input = fs::read("{input_path}")!;\n'
        + f"for _ in 0..{warmup} {{\n"
        + f"    let (first, second) = {solver}(input);\n"
        + "    print(first);\n"
        + "    print(second);\n"
        + "}\n"
        + 'print("WARMUP_DONE");\n'
        + "let _go = sys::stdin()!;\n"
        + "let t0 = time::now_ms();\n"
        + f"for _ in 0..{measured} {{\n"
        + f"    let (first, second) = {solver}(input);\n"
        + "    print(first);\n"
        + "    print(second);\n"
        + "}\n"
        + "let t1 = time::now_ms();\n"
        + 'print(f"ELAPSED_MS={t1 - t0}");\n'
    )


def make_python_driver(input_path, warmup, measured):
    base = (BENCH / "baseline.py").read_text().split('if __name__ == "__main__":')[0]
    return (
        base
        + "from time import perf_counter_ns as _clock\n"
        + 'if __name__ == "__main__":\n'
        + "    solve = (shed, waypoints, forest)[int(sys.argv[1]) - 1]\n"
        + f'    data = open("{input_path}", "r", encoding="utf-8").read()\n'
        + f"    for _ in range({warmup}):\n"
        + "        for answer in solve(data):\n"
        + "            print(answer, flush=True)\n"
        + '    print("WARMUP_DONE", flush=True)\n'
        + "    _go = sys.stdin.read()\n"
        + "    _t0 = _clock()\n"
        + f"    for _ in range({measured}):\n"
        + "        for answer in solve(data):\n"
        + "            print(answer, flush=True)\n"
        + "    _t1 = _clock()\n"
        + '    print(f"ELAPSED_MS={(_t1 - _t0) / 1e6:.6f}", flush=True)\n'
    )


def child_cpu_ms():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (r.ru_utime + r.ru_stime) * 1000.0


def parse_pass_timing(stderr_text):
    matches = [line.strip() for line in stderr_text.splitlines() if line.startswith("jit-pass-timing ")]
    if not matches:
        return None
    line = matches[-1]
    opt = re.search(r"\bopt=([a-z0-9_]+)\b", line)
    return {"raw": line, "opt": opt[1] if opt else None}


def run_steady_trial(cmd, expected_pair_lines, warmup, measured, env=None):
    expected_block = expected_pair_lines
    cpu0 = child_cpu_ms()
    p = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE, env=env)
    try:
        # Phase 1: wait for and verify every warmup answer line before releasing barrier.
        # Avoid select() on a BufferedReader: readline() may drain subsequent lines into
        # Python's user-space buffer, leaving the OS fd empty.
        signal.alarm(45)
        warmup_lines = [p.stdout.readline() for _ in range(warmup * len(expected_block))]
        marker = p.stdout.readline()
        signal.alarm(0)
        if any(not line for line in warmup_lines) or marker != b"WARMUP_DONE\n":
            extra, err = p.communicate(timeout=15)
            raise RuntimeError(
                f"missing WARMUP_DONE marker for {cmd}: {marker!r} err={err.decode()[-800:]}"
            )
        expected_warmup = expected_block * warmup
        if warmup_lines != expected_warmup:
            raise RuntimeError(f"warmup answer mismatch for {cmd}: {warmup_lines[:4]!r}")

        # Phase 2: release barrier and time measured batch.
        signal.alarm(90)
        t0 = clock()
        p.stdin.write(b"GO\n")
        p.stdin.close()
        p.stdin = None
        measured_lines = [p.stdout.readline() for _ in range(measured * len(expected_block))]
        t1 = clock()
        signal.alarm(0)

        elapsed_line = p.stdout.readline()
        extra, err = p.communicate(timeout=30)
        cpu_ms = child_cpu_ms() - cpu0
        if p.returncode != 0:
            raise RuntimeError(f"child exited {p.returncode} for {cmd}: {err.decode()[-1000:]}")
        if extra:
            raise RuntimeError(f"unexpected trailing stdout for {cmd}: {extra[:200]!r}")
        expected_measured = expected_block * measured
        if measured_lines != expected_measured:
            raise RuntimeError(f"measured answer mismatch for {cmd}: {measured_lines[:4]!r}")
        em = re.fullmatch(rb"ELAPSED_MS=([0-9]+(?:\.[0-9]+)?)\n", elapsed_line)
        if not em:
            raise RuntimeError(f"missing ELAPSED_MS line for {cmd}: {elapsed_line!r}")

        return {
            "barrier_ms_per_solve": ((t1 - t0) / 1e6 / measured) if measured else 0.0,
            "in_process_ms_per_solve": (float(em[1]) / measured) if measured else 0.0,
            "in_process_ms_total": float(em[1]),
            "process_cpu_ms_total": cpu_ms,
            "stderr": err.decode(),
        }
    finally:
        signal.alarm(0)
        if p.poll() is None:
            p.kill()
            p.wait()


def parse_cli_ops(stderr_text):
    m = re.search(r"\b(\d+) ops\b", stderr_text)
    return int(m[1]) if m else None


def main(old_cli, tier_runner, rounds, out_path):
    old_cli = Path(old_cli).resolve()
    tier_runner = Path(tier_runner).resolve()
    out_path = Path(out_path).resolve()
    signal.signal(signal.SIGALRM, measure.expired)

    revision = sp.check_output(["git", "rev-parse", "HEAD"], cwd=BENCH, text=True).strip()
    records = [
        {
            "kind": "meta",
            "protocol": "steady_state_v1",
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "python": sys.version,
            "revision": revision,
            "release_flags": (
                "cargo -j3 --offline --locked --release --no-default-features "
                "CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_DEBUG=0"
            ),
            "binaries": {
                "baseline_interp": str(old_cli),
                "interp_runner": str(tier_runner),
                "jit_ecs_sync": str(tier_runner),
                "python": sys.executable,
            },
            "sha256": {
                "baseline_interp": hashlib.sha256(old_cli.read_bytes()).hexdigest(),
                "tier_runner": hashlib.sha256(tier_runner.read_bytes()).hexdigest(),
                "python": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
            },
            "rounds": rounds,
            "warmup_rotation": 1,
            "caveats": [
                "Synchronous JIT compilation runs during the warmup batch and is reported separately in compile_and_ops.",
                "In-process timer uses std::time::now_ms() (integer wall-clock ms) in Lina and time.perf_counter_ns() (monotonic ns) in CPython.",
                "barrier_ms_per_solve uses identical parent time.perf_counter_ns() across a blocking OS pipe barrier for all four programs.",
                "No --without-ecs is used; standard ECS is loaded in baseline_interp, interp_runner, and jit_ecs_sync.",
                "interp_runner runs the exact same inlined source and binary as jit_ecs_sync with --mode off to separate runner/inlining effects from JIT.",
            ],
        }
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for day, solver, warmup, measured in CASES:
            case_input, expected_str = measure.large[day - 1]
            expected_lines = [line.encode() + b"\n" for line in expected_str.split(" ")]
            input_path = tmp / f"input_{day:02}.txt"
            input_path.write_text(case_input, encoding="utf-8")
            sha_before = hashlib.sha256(input_path.read_bytes()).hexdigest()

            module = f"day{day:02}.lina"
            shutil.copy(BENCH / module, tmp / module)

            driver = tmp / f"steady_{day:02}.lina"
            driver.write_text(make_lina_driver(day, solver, input_path, warmup, measured, flat=False))

            flat_full = tmp / f"steady_{day:02}_flat.lina"
            flat_full.write_text(make_lina_driver(day, solver, input_path, warmup, measured, flat=True))

            flat_warmup = tmp / f"warmup_{day:02}_flat.lina"
            flat_warmup.write_text(make_lina_driver(day, solver, input_path, warmup, 0, flat=True))

            py_driver = tmp / f"steady_{day:02}.py"
            py_driver.write_text(make_python_driver(input_path, warmup, measured))

            # Separate compilation & native_ops verification: warmup-only vs full.
            warmup_check = run_steady_trial(
                [str(tier_runner), "--mode", "sync", "--report", str(flat_warmup)],
                expected_lines, warmup, 0,
            )
            warmup_rep = parse_report(warmup_check["stderr"])
            if (
                warmup_rep["compiled"] != 1
                or warmup_rep["failed"] != 0
                or warmup_rep["inert"]
                or (os.environ.get("LINA_LAZY_STD") == "0" and not warmup_rep["inert_bodies"])
                or warmup_rep["native_ops"] == 0
                or len(warmup_rep["bodies"]) != 1
            ):
                raise RuntimeError(f"day {day} warmup failed tier checks: {warmup_rep}")

            full_check = run_steady_trial(
                [str(tier_runner), "--mode", "sync", "--report", str(flat_full)],
                expected_lines, warmup, measured,
            )
            full_rep = parse_report(full_check["stderr"])
            if (
                full_rep["compiled"] != 1
                or full_rep["failed"] != 0
                or full_rep["inert"]
                or full_rep["inert_bodies"] != warmup_rep["inert_bodies"]
                or len(full_rep["bodies"]) != 1
                or full_rep["bodies"][0]["body"] != warmup_rep["bodies"][0]["body"]
                or full_rep["bodies"][0]["name"] != warmup_rep["bodies"][0]["name"]
            ):
                raise RuntimeError(f"day {day} full run compiled outside warmup or drifted: {full_rep}")

            measured_body_native_ops = (
                full_rep["bodies"][0]["native_ops"] - warmup_rep["bodies"][0]["native_ops"]
            )
            measured_interp_ops = full_rep["interpreted_ops"] - warmup_rep["interpreted_ops"]
            measured_total_ops = full_rep["total_ops"] - warmup_rep["total_ops"]
            if measured_body_native_ops <= 0 or measured_total_ops <= 0:
                raise RuntimeError(f"day {day} missing measured native ops: {warmup_rep} -> {full_rep}")

            # Verify equivalent work between baseline_interp CLI and tier-runner.
            cli_check = run_steady_trial(
                [str(old_cli), "run", str(driver)],
                expected_lines, warmup, measured,
            )
            cli_total_ops = parse_cli_ops(cli_check["stderr"])

            records.append({
                "kind": "compile_and_ops",
                "day": day,
                "solver": solver,
                "input_sha256": sha_before,
                "input_bytes": len(case_input.encode("utf-8")),
                "answer": expected_str,
                "warmup": warmup,
                "measured": measured,
                "hot_body": warmup_rep["bodies"][0]["body"],
                "hot_name": warmup_rep["bodies"][0]["name"],
                "compile_ms": warmup_rep["compile_ms"],
                "install_ms": warmup_rep["bodies"][0]["install_ms"],
                "code_bytes": warmup_rep["bodies"][0]["code_bytes"],
                "chunk_ops": warmup_rep["bodies"][0]["chunk_ops"],
                "inert": full_rep["inert"],
                "inert_bodies": full_rep["inert_bodies"],
                "warmup_report": warmup_rep["raw"],
                "full_report": full_rep["raw"],
                "warmup_interpreted_ops": warmup_rep["interpreted_ops"],
                "warmup_native_ops": warmup_rep["native_ops"],
                "measured_interpreted_ops": measured_interp_ops,
                "measured_body_native_ops": measured_body_native_ops,
                "measured_total_ops": measured_total_ops,
                "measured_native_ops_per_solve": measured_body_native_ops / measured,
                "measured_total_ops_per_solve": measured_total_ops / measured,
                "measured_native_share": measured_body_native_ops / measured_total_ops,
                "baseline_cli_total_ops": cli_total_ops,
                "ops_delta_cli_vs_jit": (
                    cli_total_ops - full_rep["total_ops"] if cli_total_ops is not None else None
                ),
            })

            commands = {
                "baseline_interp": [str(old_cli), "run", str(driver)],
                "interp_runner": [str(tier_runner), "--mode", "off", str(flat_full)],
                "jit_ecs_sync": [str(tier_runner), "--mode", "sync", "--report", str(flat_full)],
                "python": [sys.executable, "-B", str(py_driver), str(day)],
            }
            order = list(commands)
            barrier = {k: [] for k in order}
            in_proc = {k: [] for k in order}
            cpu_tot = {k: [] for k in order}
            loads = []

            for i in range(-1, rounds):
                loads.append(os.getloadavg()[0])
                start = max(i, 0) % len(order)
                for name in order[start:] + order[:start]:
                    res = run_steady_trial(commands[name], expected_lines, warmup, measured)
                    if name == "jit_ecs_sync":
                        rep = parse_report(res["stderr"])
                        if (
                            rep["compiled"] != 1
                            or rep["failed"] != 0
                            or rep["inert"]
                            or rep["inert_bodies"] != full_rep["inert_bodies"]
                            or rep["native_ops"] != full_rep["native_ops"]
                        ):
                            raise RuntimeError(f"day {day} round {i} tier report drifted: {rep}")
                    if i >= 0:
                        barrier[name].append(res["barrier_ms_per_solve"])
                        in_proc[name].append(res["in_process_ms_per_solve"])
                        cpu_tot[name].append(res["process_cpu_ms_total"])

            sha_after = hashlib.sha256(input_path.read_bytes()).hexdigest()
            if sha_after != sha_before:
                raise RuntimeError(f"input mutated during day {day}: {sha_before} != {sha_after}")

            records.append({
                "kind": "steady_state",
                "day": day,
                "solver": solver,
                "input_sha256": sha_before,
                "input_sha256_after": sha_after,
                "answer": expected_str,
                "warmup": warmup,
                "measured": measured,
                "rounds": rounds,
                "load_samples": loads[1:],
                "load_median": statistics.median(loads[1:]),
                "barrier_ms_per_solve": barrier,
                "in_process_ms_per_solve": in_proc,
                "process_cpu_ms_total": cpu_tot,
                "median_barrier_ms_per_solve": {k: statistics.median(v) for k, v in barrier.items()},
                "median_in_process_ms_per_solve": {k: statistics.median(v) for k, v in in_proc.items()},
                "median_cpu_ms_total": {k: statistics.median(v) for k, v in cpu_tot.items()},
            })

    out_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    for r in records:
        print(json.dumps(r), flush=True)


def stats_summary(values):
    sv = sorted(values)
    n = len(sv)
    q1 = sv[n // 4]
    q3 = sv[(3 * n) // 4]
    return {
        "median": statistics.median(sv),
        "min": sv[0],
        "max": sv[-1],
        "iqr": q3 - q1,
        "stdev": statistics.stdev(sv) if n >= 2 else 0.0,
    }


def main_combined(tier_runner, rounds, out_path):
    tier_runner = Path(tier_runner).resolve()
    out_path = Path(out_path).resolve()
    signal.signal(signal.SIGALRM, measure.expired)

    revision = sp.check_output(["git", "rev-parse", "HEAD"], cwd=BENCH, text=True).strip()
    base_env = dict(os.environ)
    env_default_check = dict(base_env, LINA_JIT_PASS_TIMING="1")
    env_speed = dict(base_env, LINA_TIER_OPT_LEVEL="speed")
    env_speed_check = dict(base_env, LINA_TIER_OPT_LEVEL="speed", LINA_JIT_PASS_TIMING="1")

    records = [
        {
            "kind": "meta",
            "protocol": "steady_state_combined_v1",
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "python": sys.version,
            "revision": revision,
            "release_flags": (
                "cargo -j3 --offline --locked --release --no-default-features "
                "CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_DEBUG=0"
            ),
            "binaries": {
                "combined_interp": str(tier_runner),
                "jit_default": str(tier_runner),
                "jit_speed": str(tier_runner),
                "python": sys.executable,
            },
            "sha256": {
                "tier_runner": hashlib.sha256(tier_runner.read_bytes()).hexdigest(),
                "python": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
            },
            "rounds": rounds,
            "warmup_rotation": 1,
            "caveats": [
                "Synchronous JIT compilation runs during warmup and is reported separately in compile_and_ops.",
                "In-process timer uses std::time::now_ms() (integer wall-clock ms) in Lina and time.perf_counter_ns() (monotonic ns) in CPython.",
                "barrier_ms_per_solve uses identical parent time.perf_counter_ns() across a blocking OS pipe barrier for all four programs.",
                "No --without-ecs is used; standard ECS is loaded in combined_interp, jit_default, and jit_speed.",
                "Opt level reaching Cranelift is verified with LINA_JIT_PASS_TIMING=1 during separate pre-timing checks (not enabled during timed rounds).",
            ],
        }
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for day, solver, warmup, measured in CASES:
            case_input, expected_str = measure.large[day - 1]
            expected_lines = [line.encode() + b"\n" for line in expected_str.split(" ")]
            input_path = tmp / f"input_{day:02}.txt"
            input_path.write_text(case_input, encoding="utf-8")
            sha_before = hashlib.sha256(input_path.read_bytes()).hexdigest()

            flat_full = tmp / f"steady_{day:02}_flat.lina"
            flat_full.write_text(make_lina_driver(day, solver, input_path, warmup, measured, flat=True))
            flat_warmup = tmp / f"warmup_{day:02}_flat.lina"
            flat_warmup.write_text(make_lina_driver(day, solver, input_path, warmup, 0, flat=True))
            py_driver = tmp / f"steady_{day:02}.py"
            py_driver.write_text(make_python_driver(input_path, warmup, measured))

            tier_meta = {}
            for variant, want_opt, check_env in [
                ("jit_default", "none", env_default_check),
                ("jit_speed", "speed", env_speed_check),
            ]:
                wc = run_steady_trial(
                    [str(tier_runner), "--mode", "sync", "--report", str(flat_warmup)],
                    expected_lines, warmup, 0, env=check_env,
                )
                wrep = parse_report(wc["stderr"])
                wpt = parse_pass_timing(wc["stderr"])
                if (
                    not wpt
                    or wpt["opt"] != want_opt
                    or wrep["compiled"] != 1
                    or wrep["failed"] != 0
                    or wrep["inert"]
                    or (os.environ.get("LINA_LAZY_STD") == "0" and not wrep["inert_bodies"])
                    or wrep["native_ops"] == 0
                ):
                    raise RuntimeError(f"day {day} {variant} warmup check failed: {wrep} {wpt}")

                fc = run_steady_trial(
                    [str(tier_runner), "--mode", "sync", "--report", str(flat_full)],
                    expected_lines, warmup, measured, env=check_env,
                )
                frep = parse_report(fc["stderr"])
                fpt = parse_pass_timing(fc["stderr"])
                if (
                    not fpt
                    or fpt["opt"] != want_opt
                    or frep["compiled"] != 1
                    or frep["failed"] != 0
                    or frep["inert"]
                    or frep["inert_bodies"] != wrep["inert_bodies"]
                    or frep["bodies"][0]["body"] != wrep["bodies"][0]["body"]
                ):
                    raise RuntimeError(f"day {day} {variant} full check failed: {frep} {fpt}")

                m_native = frep["bodies"][0]["native_ops"] - wrep["bodies"][0]["native_ops"]
                m_total = frep["total_ops"] - wrep["total_ops"]
                tier_meta[variant] = {
                    "opt_verified": wpt["opt"],
                    "pass_timing_warmup": wpt["raw"],
                    "pass_timing_full": fpt["raw"],
                    "hot_body": wrep["bodies"][0]["body"],
                    "hot_name": wrep["bodies"][0]["name"],
                    "compile_ms_warmup": wrep["compile_ms"],
                    "install_ms_warmup": wrep["bodies"][0]["install_ms"],
                    "compile_ms_full": frep["compile_ms"],
                    "code_bytes": frep["bodies"][0]["code_bytes"],
                    "chunk_ops": frep["bodies"][0]["chunk_ops"],
                    "inert_bodies": frep["inert_bodies"],
                    "measured_native_ops": m_native,
                    "measured_total_ops": m_total,
                    "measured_native_ops_per_solve": m_native / measured,
                    "measured_native_share": m_native / m_total,
                    "expected_full_native_ops": frep["native_ops"],
                    "expected_full_total_ops": frep["total_ops"],
                    "warmup_report": wrep["raw"],
                    "full_report": frep["raw"],
                }

            records.append({
                "kind": "compile_and_ops",
                "day": day,
                "solver": solver,
                "input_sha256": sha_before,
                "input_bytes": len(case_input.encode("utf-8")),
                "answer": expected_str,
                "warmup": warmup,
                "measured": measured,
                "variants": tier_meta,
            })

            commands = {
                "combined_interp": ([str(tier_runner), "--mode", "off", str(flat_full)], base_env),
                "jit_default": ([str(tier_runner), "--mode", "sync", "--report", str(flat_full)], base_env),
                "jit_speed": ([str(tier_runner), "--mode", "sync", "--report", str(flat_full)], env_speed),
                "python": ([sys.executable, "-B", str(py_driver), str(day)], base_env),
            }
            order = list(commands)
            barrier = {k: [] for k in order}
            in_proc = {k: [] for k in order}
            cpu_tot = {k: [] for k in order}
            loads = []

            for i in range(-1, rounds):
                loads.append(os.getloadavg()[0])
                start = max(i, 0) % len(order)
                for name in order[start:] + order[:start]:
                    cmd, cenv = commands[name]
                    res = run_steady_trial(cmd, expected_lines, warmup, measured, env=cenv)
                    if name in tier_meta:
                        rep = parse_report(res["stderr"])
                        tm = tier_meta[name]
                        if (
                            rep["compiled"] != 1
                            or rep["failed"] != 0
                            or rep["inert"]
                            or rep["inert_bodies"] != tm["inert_bodies"]
                            or rep["native_ops"] != tm["expected_full_native_ops"]
                        ):
                            raise RuntimeError(f"day {day} {name} round {i} drifted: {rep}")
                    if i >= 0:
                        barrier[name].append(res["barrier_ms_per_solve"])
                        in_proc[name].append(res["in_process_ms_per_solve"])
                        cpu_tot[name].append(res["process_cpu_ms_total"])

            sha_after = hashlib.sha256(input_path.read_bytes()).hexdigest()
            if sha_after != sha_before:
                raise RuntimeError(f"input mutated during day {day}: {sha_before} != {sha_after}")

            b_stats = {k: stats_summary(v) for k, v in barrier.items()}
            i_stats = {k: stats_summary(v) for k, v in in_proc.items()}
            c_stats = {k: stats_summary(v) for k, v in cpu_tot.items()}
            records.append({
                "kind": "steady_state",
                "day": day,
                "solver": solver,
                "input_sha256": sha_before,
                "input_sha256_after": sha_after,
                "answer": expected_str,
                "warmup": warmup,
                "measured": measured,
                "rounds": rounds,
                "load_samples": loads[1:],
                "load_median": statistics.median(loads[1:]),
                "barrier_ms_per_solve": barrier,
                "in_process_ms_per_solve": in_proc,
                "process_cpu_ms_total": cpu_tot,
                "barrier_stats": b_stats,
                "in_process_stats": i_stats,
                "cpu_total_stats": c_stats,
                "ratios_vs_combined_interp": {
                    k: b_stats["combined_interp"]["median"] / b_stats[k]["median"] for k in order
                },
                "ratios_vs_python": {
                    k: b_stats[k]["median"] / b_stats["python"]["median"] for k in order
                },
            })

    out_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    for r in records:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--combined":
        main_combined(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 5:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        raise SystemExit(
            "usage: steady_state.py OLD_CLI TIER_RUNNER ROUNDS OUT_JSONL\n"
            "       steady_state.py --combined TIER_RUNNER ROUNDS OUT_JSONL"
        )
