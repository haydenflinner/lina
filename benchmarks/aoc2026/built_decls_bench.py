"""Benchmark build-time declaration/body-span indexing vs lazy and eager stdlib.

Run under `flock /tmp/lina-658-660-timing.lock` and `build-lock`:
    python3 benchmarks/aoc2026/built_decls_bench.py ./target/release/lina 15
"""
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess as sp
import sys
from pathlib import Path
from time import perf_counter_ns as clock


NORM_DURATION = re.compile(rb" in [0-9.]+(ms|s|\xc2\xb5s)\.")


def norm(raw: bytes) -> bytes:
    return NORM_DURATION.sub(b" in T.", raw)


def run_once(cmd, env, stdin=None):
    kw = {"input": stdin} if stdin is not None else {"stdin": sp.DEVNULL}
    t0 = clock()
    p = sp.run(cmd, env=env, capture_output=True, **kw)
    dt_ms = (clock() - t0) / 1e6
    return p.returncode, norm(p.stdout), p.stderr, dt_ms


def bench_case(name, cmd, env_extra, stdin, runs):
    env = os.environ.copy()
    env.pop("LINA_LAZY_STD", None)
    env.pop("LINA_BUILT_DECLS", None)
    env.pop("LINA_SOLVE_TIMING", None)
    env.pop("LINA_PARSE_TIMING", None)
    env.pop("LINA_COMPILE_TIMING", None)
    env.update(env_extra)
    rc, out0, err, _ = run_once(cmd, env, stdin)
    if rc != 0:
        raise RuntimeError(f"{name} failed (rc={rc}): {err.decode(errors='replace')[:800]}")
    samples = []
    for _ in range(runs):
        rc, out, err, dt_ms = run_once(cmd, env, stdin)
        if rc != 0 or out != out0:
            raise RuntimeError(
                f"{name} unstable (rc={rc}): expected {out0!r}, got {out!r}, err={err[:400]!r}"
            )
        samples.append(dt_ms)
    return {
        "case": name,
        "runs": runs,
        "median_ms": round(statistics.median(samples), 2),
        "min_ms": round(min(samples), 2),
        "max_ms": round(max(samples), 2),
        "samples_ms": [round(x, 2) for x in samples],
    }, out0


def main(cli: str, repeats: int):
    cli_path = Path(cli).resolve()
    print(
        json.dumps(
            {
                "kind": "meta",
                "platform": platform.platform(),
                "python": sys.version,
                "cli": str(cli_path.name),
                "cli_bytes": cli_path.stat().st_size,
                "cli_sha256": hashlib.sha256(cli_path.read_bytes()).hexdigest(),
                "revision": sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "loadavg": os.getloadavg()[0],
            }
        ),
        flush=True,
    )

    eager_runs = max(5, repeats // 3)
    workloads = [
        ("print", [str(cli_path), "run", "-e", 'print("hi")'], None, [sys.executable, "-c", 'print("hi")'], None),
        ("check_run02", [str(cli_path), "check", "benchmarks/aoc2026/run02.lina"], None, None, None),
        ("run_run02", [str(cli_path), "run", "benchmarks/aoc2026/run02.lina"], b"obbvb\n", [sys.executable, "benchmarks/aoc2026/baseline.py", "2"], b"obbvb\n"),
        ("check_ex10_12", [str(cli_path), "check", "benchmarks/aoc2026/examples-10-12.lina"], None, None, None),
        ("run_ex10_12", [str(cli_path), "run", "benchmarks/aoc2026/examples-10-12.lina"], None, None, None),
    ]

    for wname, lina_cmd, lina_in, py_cmd, py_in in workloads:
        rec_built, out_built = bench_case(
            f"{wname}_built", lina_cmd, {"LINA_LAZY_STD": "1", "LINA_BUILT_DECLS": "1"}, lina_in, repeats
        )
        rec_lazy, out_lazy = bench_case(
            f"{wname}_lazy", lina_cmd, {"LINA_LAZY_STD": "1", "LINA_BUILT_DECLS": "0"}, lina_in, repeats
        )
        rec_eager, out_eager = bench_case(
            f"{wname}_eager", lina_cmd, {"LINA_LAZY_STD": "0", "LINA_BUILT_DECLS": "0"}, lina_in, eager_runs
        )
        assert out_built == out_lazy == out_eager, (wname, out_built, out_lazy, out_eager)
        print(json.dumps(rec_built), flush=True)
        print(json.dumps(rec_lazy), flush=True)
        print(json.dumps(rec_eager), flush=True)
        if py_cmd is not None:
            rec_py, out_py = bench_case(f"{wname}_cpython", py_cmd, {}, py_in, repeats)
            assert out_py == out_built, (wname, out_py, out_built)
            print(json.dumps(rec_py), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
