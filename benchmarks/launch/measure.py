"""macOS, from workspace root, after build.sh. All raw timestamps are uptime ns."""
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys

root = Path("target/launch")
# Fail if the linker moves our marker behind any executable initializer.
symbols = subprocess.check_output(["nm", "-n", root/"probe"], text=True)
marker = int(re.search(r"^([0-9a-fA-F]+) T _launch_start$", symbols, re.M)[1], 16)
inits = subprocess.check_output(["dyld_info", "-inits", root/"probe"], text=True)
first = int(re.search(r"0x[0-9a-fA-F]+", inits)[0], 16)
if marker != 0x100000000 + first:
    raise ValueError("unexpected image base or late launch marker")
out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
commands = {"mini": [], "iconv": [], "padded": [], "version": ["--version"],
            "print": ["run", "-e", "print(1)"], "day02": ["run", "benchmarks/aoc2026/run02.lina"]}
expected = {"mini": b"", "iconv": b"", "padded": b"", "print": b"1\n", "day02": b"16\n25\n"}
cases = [(case, case if not args else "probe") for case, args in commands.items() if case != "version"]
cases += [(case, "lina") for case in ("print", "day02", "version")]
rng = random.Random(672)
records = []
for i in range(32):
    rng.shuffle(cases)
    for case, exe in cases:
        proc = subprocess.run([root/"parent", root/exe, *commands[case]], capture_output=True,
                              input=b"obbvb\n", check=True)
        if case == "version":
            assert b"0.2.0" in proc.stdout, proc.stdout
        else:
            assert proc.stdout == expected[case], proc.stdout
        stamps = {k: list(map(int, v)) for k, *v in map(str.split, proc.stderr.decode().splitlines())
                  if k in ("PARENT", "CONTROL", "LAUNCH")}
        start, spawned, end, minor, major = stamps["PARENT"]
        row = dict(case=case, exe=exe, round=i, wall=end-start, spawn=spawned-start,
                   minor=minor, major=major, load=os.getloadavg()[0], stamps=stamps)
        if exe == "probe":
            init, main, args, dispatch, finish = stamps["LAUNCH"]
            assert start <= init <= main <= args <= dispatch <= finish <= end
            row.update(to_init=init-start, pre_main=main-start, init_to_main=main-init,
                       arguments=dispatch-main, dispatch=finish-dispatch, exit=end-finish)
        elif exe != "lina":
            init, main, first, again, second = stamps["CONTROL"]
            assert start <= init <= main <= first <= again <= second <= end
            row.update(to_init=init-start, pre_main=main-start, init_to_main=main-init,
                       first_malloc=first-main, next_malloc=second-again)
        records.append(row)
(out/"raw.json").write_text(json.dumps(records, indent=1))
for case, exe in sorted(cases):
    rows = [r for r in records if r["case"] == case and r["exe"] == exe and r["round"] >= 2]
    print(case, exe, {k: round(statistics.median(r[k] for r in rows)/1000, 3)
                      for k in rows[0] if k not in ("case","exe","round","major","minor","load","stamps")})
print("load", min(r["load"] for r in records), max(r["load"] for r in records))
