"""Run from benchmarks/aoc2026 with an absolute path to the release CLI."""
import ast
import hashlib
import json
import os
import platform
import resource
import signal
import re
import select
import shutil
import subprocess as sp
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock


def example(name):
    for path in sorted(Path(".").glob("examples*.lina")):
        match = re.search(r"^(?:let|const) " + name + r"(?:: str)? = (\".*\"|\[[\s\S]*?^\])",
                          path.read_text(), re.M)
        if match:
            value = ast.literal_eval(match[1])
            return "\n".join(value) if isinstance(value, list) else value
    raise ValueError(name)


a = ["--", "4,10,-3", "2,10,-1", "1,9,-3", "7"]
b = ["--", "100,-5,10", "300,-5,12", "400,-4,10", "900"]
# Each tuple contains input, expected stdout tokens and optional driver arguments.
small = [
    ("57\n57\n55\n57\n76\n78\n57\n45\n43\n78\n43\n76\n43\n78\n57\n45\n57\n76\n43\n43\n76\n", "186276 193050"),
    ("obbvb", "16 25"),
    ("###\n###\n###", "5 6"),
    ("rgbrgbrgbr\n?rv\no??v???y\n??bg?v??\n??b?????\n???\n", "16 29"),
    ("[9] [*9] [/2] [1->9] [oct] [bksp]\n", "4268 35332647"),
    (example("ex6"), "6 8,-1", *a),
    (example("D7_EX1") + "X is +1,-1 from SHOVEL\n", "10185,13797 10186,13796"),
    (example("D8_EX"), "dceacbed edebcaac"),
    (example("D9_EX1"), "290521 662985"),
    (example("day10_example"), "48384 11424"),
    (example("day11_example"), "3545 40"),
    (example("day12_example"), "19472200"),
]
large = [
    ("".join((str(i) + "\n") * i for i in range(1, 141)), "2685480 6"),
    ("roygbv" * 2000, "12005 71995"),
    (("#" * 20 + "\n") * 20, "2470 13300"),
]
other = large + [
    ("rg\nrg\n", "4 2"), ("[123] [*99] [/10] [bksp]\n", "148857222 589091"),
    (example("sparse3"), "500 -3,12", *b),
    ("SHOVEL is at -5,12\nC is at 5,10\nX is between SHOVEL and C\n", "-5,12 0,11"),
    ("Seed: abcde\nPassword start: 1\nPassword length: 0\n", " "),
    ("F-7\n|#|\nL-J\n", "50104 50104"), ("@S\n", "1 1"),
    ("acc = acc + 1 if acc > 2025", "2027 0"), (example("day12_blocked"), "unreachable"),
]


def child_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (r.ru_utime + r.ru_stime) * 1000


def expired(*_):
    raise TimeoutError("No answer from solver")


def trial(cmd, case, ready):
    data = case[0].encode()
    expected = (case[1].replace(" ", "\n") + "\n").encode()
    cpu = child_cpu()
    begin = clock()
    p = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE)
    try:
        if ready:
            if not select.select([p.stdout], [], [], 15)[0] or p.stdout.readline() != b"READY\n":
                raise RuntimeError("No ready signal", cmd)
            signal.alarm(90)
            begin = clock()
            p.stdin.write(data)
            p.stdin.close()
            out = b"".join(p.stdout.readline() for _ in range(expected.count(b"\n")))
            elapsed = clock() - begin
            p.stdin = None
            extra, err = p.communicate(timeout=15)
            out += extra
        else:
            out, err = p.communicate(data, timeout=90)
            elapsed = clock() - begin
        if p.returncode or out != expected:
            raise RuntimeError(cmd, expected, out, err[-800:])
        return elapsed / 1e6, child_cpu() - cpu
    finally:
        signal.alarm(0)
        if p.poll() is None:
            p.kill()
            p.wait()


def main(cli, repeats):
    signal.signal(signal.SIGALRM, expired)
    print(json.dumps(dict(platform=platform.platform(), python=sys.version, cli=Path(cli).name,
                          sha256=hashlib.sha256(Path(cli).read_bytes()).hexdigest(),
                          revision=sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip())))
    with tempfile.TemporaryDirectory() as root:
        for label, cases in [("example", small), ("scale", large)]:
            for day, case in enumerate(cases, 1):
                driver = Path(f"run{day:02}.lina")
                copy = Path(root) / driver
                shutil.copy(f"day{day:02}.lina", root)
                copy.write_text(re.sub(r"(?m)^(?=.*sys::stdin)", 'print("READY");\n', driver.read_text()))
                names = ["lina", "python"] if day <= 3 else ["lina"]
                def command(name, fixture, ready):
                    if name == "python":
                        return [sys.executable, "baseline.py", str(day)] + (["--ready"] if ready else [])
                    return [cli, "run", str(copy if ready else driver), *fixture[2:]]
                for name in names:
                    for check in (small[day-1], other[day-1]):
                        trial(command(name, check, False), check, False)
                for ready in (False, True):
                    times = {name: [] for name in names}
                    cpu_ms = {name: [] for name in names}
                    for i in range(repeats + 1):
                        for name in (names if i % 2 else names[::-1]):
                            ms, cpu = trial(command(name, case, ready), case, ready)
                            if i:
                                times[name].append(ms)
                                cpu_ms[name].append(cpu)
                    print(json.dumps(dict(day=day, fixture=label, window="ready" if ready else "launch",
                                          input_sha256=hashlib.sha256(case[0].encode()).hexdigest(),
                                          load=os.getloadavg()[0], process_cpu_ms=cpu_ms,
                                          ms=times, median={k: median(v) for k,v in times.items()})), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
