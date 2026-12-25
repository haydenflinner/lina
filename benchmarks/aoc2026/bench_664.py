"""Lane #664 matched steady-state benchmark reusing steady_state.py protocol.

Compares in rotated order under /tmp/lina-658-660-timing.lock:
  - stock_3bdb209_jit_default (read-only perf-659 binary, hash verified)
  - opt_664_interp            (optimized binary, --mode off)
  - opt_664_jit_default       (optimized binary, opt=none)
  - opt_664_jit_speed         (optimized binary, opt=speed)
  - opt_664_jit_speed_c64     (optimized binary, opt=speed, shadow_cap=64)
  - python                    (stock CPython 3.15.2)

Separately measures:
  - startup_cpu (warmup=0, measured=0, via getrusage)
  - compile_and_ops (LINA_JIT_PASS_TIMING=1 pre-timing check, verified opt_level)
  - steady_state (exact steady_state.py --combined barrier/in-process/CPU protocol)

Usage:
    python3 -B bench_664.py STOCK_RUNNER OPT_RUNNER ROUNDS OUT_JSONL
"""
import fcntl
import hashlib
import json
import os
import platform
import statistics
import subprocess as sp
import sys
import tempfile
from pathlib import Path

BENCH = Path(__file__).resolve().parent
os.chdir(BENCH)
sys.path.insert(0, str(BENCH))
import measure  # noqa: E402
import steady_state  # noqa: E402

EXPECTED_STOCK_SHA256 = "244418c6d39c3cd8f73825a42e7c07667302d84e34eb9152c089d812c59ff0c4"


def run_startup_only(cmd, env):
    cpu0 = steady_state.child_cpu_ms()
    p = sp.run(cmd, stdin=sp.DEVNULL, capture_output=True, timeout=30, env=env)
    cpu_ms = steady_state.child_cpu_ms() - cpu0
    if p.returncode != 0:
        raise RuntimeError(f"startup trial failed: {cmd} stderr={p.stderr.decode()[-500:]}")
    return cpu_ms


def main(stock_runner, opt_runner, rounds, out_path):
    stock_runner = Path(stock_runner).resolve()
    opt_runner = Path(opt_runner).resolve()
    out_path = Path(out_path).resolve()

    stock_sha = hashlib.sha256(stock_runner.read_bytes()).hexdigest()
    if stock_sha != EXPECTED_STOCK_SHA256:
        raise RuntimeError(
            f"stock runner sha256 mismatch: got {stock_sha}, expected {EXPECTED_STOCK_SHA256}"
        )
    opt_sha = hashlib.sha256(opt_runner.read_bytes()).hexdigest()
    py_sha = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    revision = sp.check_output(["git", "rev-parse", "HEAD"], cwd=BENCH, text=True).strip()

    base_env = dict(os.environ)
    env_none_chk = dict(base_env, LINA_JIT_PASS_TIMING="1")
    env_spd = dict(base_env, LINA_TIER_OPT_LEVEL="speed")
    env_spd_chk = dict(base_env, LINA_TIER_OPT_LEVEL="speed", LINA_JIT_PASS_TIMING="1")
    env_spd_c64 = dict(base_env, LINA_TIER_OPT_LEVEL="speed", MIMAS_TIER_SHADOW_CAP="64")
    env_spd_c64_chk = dict(
        base_env,
        LINA_TIER_OPT_LEVEL="speed",
        MIMAS_TIER_SHADOW_CAP="64",
        LINA_JIT_PASS_TIMING="1",
    )

    records = [
        {
            "kind": "meta",
            "protocol": "steady_state_combined_664_v1",
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "python": sys.version,
            "revision": revision,
            "stock_revision": "3bdb209",
            "release_flags": (
                "cargo --release --locked --offline -j3 --no-default-features "
                "CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_DEBUG=0"
            ),
            "binaries": {
                "stock_3bdb209_jit_default": str(stock_runner),
                "opt_664_interp": str(opt_runner),
                "opt_664_jit_default": str(opt_runner),
                "opt_664_jit_speed": str(opt_runner),
                "opt_664_jit_speed_c64": str(opt_runner),
                "python": sys.executable,
            },
            "sha256": {
                "stock_3bdb209": stock_sha,
                "opt_664": opt_sha,
                "python": py_sha,
            },
            "rounds": rounds,
            "warmup_rotation": 1,
        }
    ]

    with open("/tmp/lina-658-660-timing.lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for day, solver, warmup, measured in steady_state.CASES:
                case_input, expected_str = measure.large[day - 1]
                expected_lines = [line.encode() + b"\n" for line in expected_str.split(" ")]
                input_path = tmp / f"input_{day:02}.txt"
                input_path.write_text(case_input, encoding="utf-8")
                sha_before = hashlib.sha256(input_path.read_bytes()).hexdigest()

                flat_full = tmp / f"steady_{day:02}_flat.lina"
                flat_full.write_text(
                    steady_state.make_lina_driver(day, solver, input_path, warmup, measured, flat=True)
                )
                flat_warmup = tmp / f"warmup_{day:02}_flat.lina"
                flat_warmup.write_text(
                    steady_state.make_lina_driver(day, solver, input_path, warmup, 0, flat=True)
                )
                flat_zero = tmp / f"zero_{day:02}_flat.lina"
                flat_zero.write_text(
                    steady_state.make_lina_driver(day, solver, input_path, 0, 0, flat=True)
                )
                py_driver = tmp / f"steady_{day:02}.py"
                py_driver.write_text(steady_state.make_python_driver(input_path, warmup, measured))
                py_zero = tmp / f"zero_{day:02}.py"
                py_zero.write_text(steady_state.make_python_driver(input_path, 0, 0))

                # Separate startup CPU measurement (3 runs each, 0 warmup, 0 measured).
                startup_cpu = {}
                for k, cmd, env in [
                    ("stock_3bdb209_jit_default", [str(stock_runner), "--mode", "off", str(flat_zero)], base_env),
                    ("opt_664_interp", [str(opt_runner), "--mode", "off", str(flat_zero)], base_env),
                    ("python", [sys.executable, "-B", str(py_zero), str(day)], base_env),
                ]:
                    samples = [run_startup_only(cmd, env) for _ in range(3)]
                    startup_cpu[k] = steady_state.stats_summary(samples)

                # Separate compilation & native_ops verification (warmup-only vs full).
                tier_meta = {}
                for variant, runner, want_opt, check_env in [
                    ("stock_3bdb209_jit_default", stock_runner, "none", env_none_chk),
                    ("opt_664_jit_default", opt_runner, "none", env_none_chk),
                    ("opt_664_jit_speed", opt_runner, "speed", env_spd_chk),
                    ("opt_664_jit_speed_c64", opt_runner, "speed", env_spd_c64_chk),
                ]:
                    wc = steady_state.run_steady_trial(
                        [str(runner), "--mode", "sync", "--report", str(flat_warmup)],
                        expected_lines,
                        warmup,
                        0,
                        env=check_env,
                    )
                    wrep = steady_state.parse_report(wc["stderr"])
                    wpt = steady_state.parse_pass_timing(wc["stderr"])
                    if (
                        not wpt
                        or wpt["opt"] != want_opt
                        or wrep["compiled"] != 1
                        or wrep["failed"] != 0
                        or wrep["inert"]
                        or not wrep["inert_bodies"]
                        or wrep["native_ops"] == 0
                    ):
                        raise RuntimeError(f"day {day} {variant} warmup check failed: {wrep} {wpt}")

                    fc = steady_state.run_steady_trial(
                        [str(runner), "--mode", "sync", "--report", str(flat_full)],
                        expected_lines,
                        warmup,
                        measured,
                        env=check_env,
                    )
                    frep = steady_state.parse_report(fc["stderr"])
                    fpt = steady_state.parse_pass_timing(fc["stderr"])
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
                        "compile_ms_warmup": wrep["compile_ms"],
                        "install_ms_warmup": wrep["bodies"][0]["install_ms"],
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

                records.append(
                    {
                        "kind": "compile_and_ops",
                        "day": day,
                        "solver": solver,
                        "input_sha256": sha_before,
                        "input_bytes": len(case_input.encode("utf-8")),
                        "answer": expected_str,
                        "warmup": warmup,
                        "measured": measured,
                        "startup_cpu_ms": startup_cpu,
                        "variants": tier_meta,
                    }
                )

                commands = {
                    "stock_3bdb209_jit_default": (
                        [str(stock_runner), "--mode", "sync", "--report", str(flat_full)],
                        base_env,
                    ),
                    "opt_664_interp": ([str(opt_runner), "--mode", "off", str(flat_full)], base_env),
                    "opt_664_jit_default": (
                        [str(opt_runner), "--mode", "sync", "--report", str(flat_full)],
                        base_env,
                    ),
                    "opt_664_jit_speed": (
                        [str(opt_runner), "--mode", "sync", "--report", str(flat_full)],
                        env_spd,
                    ),
                    "opt_664_jit_speed_c64": (
                        [str(opt_runner), "--mode", "sync", "--report", str(flat_full)],
                        env_spd_c64,
                    ),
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
                        res = steady_state.run_steady_trial(
                            cmd, expected_lines, warmup, measured, env=cenv
                        )
                        if name in tier_meta:
                            rep = steady_state.parse_report(res["stderr"])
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
                    raise RuntimeError(f"input mutated during day {day}")

                b_stats = {k: steady_state.stats_summary(v) for k, v in barrier.items()}
                i_stats = {k: steady_state.stats_summary(v) for k, v in in_proc.items()}
                c_stats = {k: steady_state.stats_summary(v) for k, v in cpu_tot.items()}
                records.append(
                    {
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
                        "ratios_vs_stock": {
                            k: b_stats["stock_3bdb209_jit_default"]["median"] / b_stats[k]["median"]
                            for k in order
                        },
                        "ratios_vs_python": {
                            k: b_stats[k]["median"] / b_stats["python"]["median"] for k in order
                        },
                    }
                )

    out_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    for r in records:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: bench_664.py STOCK_RUNNER OPT_RUNNER ROUNDS OUT_JSONL")
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
