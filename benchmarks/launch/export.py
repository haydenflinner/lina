"""Export one real launch per workload, nearest its probe median. No time stitching."""
import json
from pathlib import Path
from statistics import median
import sys

raw = json.loads(Path(sys.argv[1]).read_text())
events = []
for pid, name in enumerate(("print", "day02"), 1):
    rows = [r for r in raw if r["exe"] == "probe" and r["case"] == name and r["round"] >= 2]
    center = median(r["wall"] for r in rows)
    row = min(rows, key=lambda r: abs(r["wall"] - center))
    start, spawned, end, minor, major = row["stamps"]["PARENT"]
    init, entry, parse, dispatch, finish = row["stamps"]["LAUNCH"]
    labels = ["spawn to first initializer", "initializers + Rust startup", "hook and args",
              "CLI parsing and flags", "dispatch", "report, exit and wait4"]
    bounds = [start, init, entry, parse, dispatch, finish, end]
    events.append(dict(ph="M", name="process_name", pid=pid, tid=1,
                       args={"name": f"{name} | round {row['round']}"}))
    for tid, title in [(1, "launch phases"), (2, "parent")]:
        events.append(dict(ph="M", name="thread_name", tid=tid, pid=pid, args={"name":title}))
    for label, a, b in zip(labels, bounds, bounds[1:]):
        events.append(dict(ph="X", name=label, pid=pid, tid=1, cat="launch",
                           ts=(a-start)/1000, dur=(b-a)/1000))
    events.append(dict(ph="X", name="posix_spawn", pid=pid, tid=2, cat="parent",
                       ts=0, dur=(spawned-start)/1000, args={"minor_faults_child":minor,
                                                             "major_faults_child":major}))
with open(sys.argv[2], "x") as f:
    json.dump(dict(traceEvents=events, displayTimeUnit="ms", metadata={
        "clock":"CLOCK_UPTIME_RAW, separate launches aligned at parent spawn",
        "revision":"b4eecab + probe"}), f)
