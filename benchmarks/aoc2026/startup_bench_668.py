"""Shared fresh-process startup benchmark for Lina, CPython, and Julia (#667/#668).

Measures direct fresh-process wall and CPU time (user + sys via RUSAGE_CHILDREN)
for `print(1)` and a matched Day 2 (`waypoints`) solver with identical stdin,
randomized interleaved rounds, answer verification, and separate first-ever vs
warm-filesystem measurements.

Run under `/tmp/lina-658-660-timing.lock` and `build-lock`:
    flock /tmp/lina-658-660-timing.lock \
      python3 -B benchmarks/aoc2026/startup_bench_668.py \
        --lina ./target/release/lina \
        --julia /tmp/lina-julia-668/julia-1.13.5/bin/julia \
        --julia-depot /tmp/lina-julia-668/depot \
        --rounds 12 --mode both
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import resource
import shutil
import statistics
import subprocess as sp
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns as clock


REPO_ROOT = Path(__file__).resolve().parents[2]
DAY02_LINA = REPO_ROOT / "benchmarks/aoc2026/run02.lina"
DAY02_PY = REPO_ROOT / "benchmarks/aoc2026/day02_668.py"
DAY02_JL = REPO_ROOT / "benchmarks/aoc2026/day02_668.jl"


def child_usage():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime * 1000.0, r.ru_stime * 1000.0


def run_once(cmd: list[str], env: dict[str, str], stdin_bytes: bytes | None, expected: bytes):
    u0, s0 = child_usage()
    t0 = clock()
    if stdin_bytes is None:
        p = sp.run(cmd, env=env, stdin=sp.DEVNULL, capture_output=True, check=False)
    else:
        p = sp.run(cmd, env=env, input=stdin_bytes, capture_output=True, check=False)
    wall_ms = (clock() - t0) / 1e6
    u1, s1 = child_usage()
    user_ms = max(0.0, u1 - u0)
    sys_ms = max(0.0, s1 - s0)
    cpu_ms = user_ms + sys_ms
    if p.returncode != 0 or p.stdout != expected:
        raise RuntimeError(
            f"command failed/mismatched: cmd={cmd!r} rc={p.returncode} "
            f"expected={expected!r} got={p.stdout!r} stderr={p.stderr[:500]!r}"
        )
    return {
        "wall_ms": round(wall_ms, 3),
        "user_ms": round(user_ms, 3),
        "sys_ms": round(sys_ms, 3),
        "cpu_ms": round(cpu_ms, 3),
    }


def make_env(base_env: dict[str, str], runtime: str, julia_depot: str | None, lina_env: dict[str, str]):
    env = base_env.copy()
    for k in (
        "LINA_LAZY_STD",
        "LINA_BUILT_DECLS",
        "LINA_SOLVE_TIMING",
        "LINA_PARSE_TIMING",
        "LINA_COMPILE_TIMING",
    ):
        env.pop(k, None)
    if runtime == "julia" and julia_depot is not None:
        env["JULIA_DEPOT_PATH"] = julia_depot
        env["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
    elif runtime == "lina":
        env.update(lina_env)
    return env


def summarize(samples: list[dict[str, float]]):
    walls = [s["wall_ms"] for s in samples]
    cpus = [s["cpu_ms"] for s in samples]
    users = [s["user_ms"] for s in samples]
    syss = [s["sys_ms"] for s in samples]
    return {
        "n": len(samples),
        "wall_median_ms": round(statistics.median(walls), 3),
        "wall_min_ms": round(min(walls), 3),
        "wall_max_ms": round(max(walls), 3),
        "cpu_median_ms": round(statistics.median(cpus), 3),
        "cpu_min_ms": round(min(cpus), 3),
        "cpu_max_ms": round(max(cpus), 3),
        "user_median_ms": round(statistics.median(users), 3),
        "sys_median_ms": round(statistics.median(syss), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lina", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--julia", required=True)
    ap.add_argument("--julia-depot", required=True)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=668)
    ap.add_argument("--mode", choices=("first", "warm", "both"), default="both")
    ap.add_argument("--label", default="default")
    ap.add_argument("--lina-env", action="append", default=[])
    ap.add_argument("--day02-input", default="obbvb\n")
    ap.add_argument("--day02-expected", default="16\n25\n")
    ap.add_argument("--out-first", default=None)
    ap.add_argument("--out-warm", default=None)
    ap.add_argument("--workloads", default="print1,day02")
    ap.add_argument("--fresh-julia-depot-for-first", action="store_true")
    args = ap.parse_args()

    if args.rounds < 10 and args.mode in ("warm", "both"):
        raise ValueError(f"--rounds must be >= 10, got {args.rounds}")

    lina_path = Path(args.lina).resolve()
    python_path = Path(shutil.which(args.python) or args.python)
    julia_path = Path(args.julia).resolve()
    depot_path = Path(args.julia_depot).resolve()
    depot_path.mkdir(parents=True, exist_ok=True)

    lina_env: dict[str, str] = {}
    for kv in args.lina_env:
        k, v = kv.split("=", 1)
        lina_env[k] = v

    selected = [w.strip() for w in args.workloads.split(",") if w.strip()]
    day02_in = args.day02_input.encode()
    day02_exp = args.day02_expected.encode()

    workloads = {
        "print1": {
            "stdin": None,
            "expected": b"1\n",
            "cmds": {
                "lina": [str(lina_path), "run", "-e", "print(1)"],
                "python": [str(python_path), "-c", "print(1)"],
                "julia": [str(julia_path), "--startup-file=no", "-e", "println(1)"],
            },
        },
        "day02": {
            "stdin": day02_in,
            "expected": day02_exp,
            "cmds": {
                "lina": [str(lina_path), "run", str(DAY02_LINA)],
                "python": [str(python_path), str(DAY02_PY)],
                "julia": [str(julia_path), "--startup-file=no", str(DAY02_JL)],
            },
        },
    }

    # Capture versions AFTER the first-ever pass so `--version` does not warm the OS page cache.
    def build_meta(phase: str, py_ver: str, jl_ver: str):
        return {
            "kind": "meta",
            "phase": phase,
            "label": args.label,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_bin": str(python_path),
            "python_version": py_ver,
            "julia_bin": str(julia_path),
            "julia_version": jl_ver,
            "julia_depot": str(depot_path),
            "julia_flags": ["--startup-file=no"],
            "lina_bin": str(lina_path),
            "lina_bytes": lina_path.stat().st_size,
            "lina_sha256": hashlib.sha256(lina_path.read_bytes()).hexdigest(),
            "lina_env": lina_env,
            "git_rev": git_rev,
            "seed": args.seed,
            "rounds": args.rounds,
            "day02_input_sha256": hashlib.sha256(day02_in).hexdigest(),
            "day02_expected": args.day02_expected,
            "loadavg_start": round(loadavg_start, 2),
        }

    git_rev = sp.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    loadavg_start = os.getloadavg()[0]

    def emit(records: list[dict], out_path: str | None):
        if out_path:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
        for rec in records:
            print(json.dumps(rec), flush=True)

    first_records: list[dict] = []
    if args.mode in ("first", "both"):
        tmp_depot = None
        first_depot = str(depot_path)
        if args.fresh_julia_depot_for_first:
            tmp_depot = tempfile.mkdtemp(prefix="julia-first-depot-")
            first_depot = tmp_depot
        try:
            rng = random.Random(args.seed)
            for wname in selected:
                w = workloads[wname]
                order = list(w["cmds"].keys())
                rng.shuffle(order)
                for rt in order:
                    env = make_env(os.environ, rt, first_depot, lina_env)
                    sample = run_once(w["cmds"][rt], env, w["stdin"], w["expected"])
                    first_records.append(
                        {
                            "kind": "first_sample",
                            "label": args.label,
                            "workload": wname,
                            "runtime": rt,
                            "loadavg": round(os.getloadavg()[0], 2),
                            **sample,
                        }
                    )
        finally:
            if tmp_depot is not None:
                shutil.rmtree(tmp_depot, ignore_errors=True)

    py_ver = sp.check_output([str(python_path), "--version"], text=True).strip()
    jl_env = make_env(os.environ, "julia", str(depot_path), lina_env)
    jl_ver = sp.check_output([str(julia_path), "--startup-file=no", "--version"], env=jl_env, text=True).strip()

    if args.mode in ("first", "both"):
        emit([build_meta("first", py_ver, jl_ver), *first_records], args.out_first)

    if args.mode in ("warm", "both"):
        warm_records = [build_meta("warm", py_ver, jl_ver)]
        rng = random.Random(args.seed + 1)
        # Warm filesystem / OS cache once per runtime per workload.
        for wname in selected:
            w = workloads[wname]
            for rt, cmd in w["cmds"].items():
                env = make_env(os.environ, rt, str(depot_path), lina_env)
                run_once(cmd, env, w["stdin"], w["expected"])

        for wname in selected:
            w = workloads[wname]
            samples: dict[str, list[dict[str, float]]] = {rt: [] for rt in w["cmds"]}
            orders = []
            for r_idx in range(args.rounds):
                order = list(w["cmds"].keys())
                rng.shuffle(order)
                orders.append(order)
                for rt in order:
                    env = make_env(os.environ, rt, str(depot_path), lina_env)
                    s = run_once(w["cmds"][rt], env, w["stdin"], w["expected"])
                    samples[rt].append(s)
                    warm_records.append(
                        {
                            "kind": "warm_sample",
                            "label": args.label,
                            "workload": wname,
                            "round": r_idx,
                            "runtime": rt,
                            "loadavg": round(os.getloadavg()[0], 2),
                            **s,
                        }
                    )
            for rt, rt_samples in samples.items():
                warm_records.append(
                    {
                        "kind": "warm_summary",
                        "label": args.label,
                        "workload": wname,
                        "runtime": rt,
                        "orders": orders,
                        "loadavg_end": round(os.getloadavg()[0], 2),
                        **summarize(rt_samples),
                    }
                )
        emit(warm_records, args.out_warm)


if __name__ == "__main__":
    main()
