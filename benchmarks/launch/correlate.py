"""macOS: python3 correlate.py OUT.json LINA run -e 'print(1)'"""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def merge(doc, start, spawned, end):
    meta = doc["metadata"]
    anchor = meta["clock"]["recorder_init_uptime_raw_ns"]
    if not (start <= anchor <= end and start <= spawned <= end):
        raise ValueError("child clock is outside parent lifetime")
    events = doc["traceEvents"]
    for event in events:
        if "ts" in event and event["ph"] != "M":
            event["ts"] += (anchor - start) / 1000
    pid = meta["pid"]
    tid = max([0] + [int(e["tid"]) for e in events if e.get("pid") == pid]) + 1
    for i, (label, left, right) in enumerate([
        ("spawn to wait4 return", start, end),
        ("posix_spawn call", start, spawned),
        ("spawn to CLI clock anchor", start, anchor),
    ]):
        events.append(dict(ph="M", name="thread_name", pid=pid, tid=tid+i,
                           args={"name":label}))
        events.append(dict(ph="X", pid=pid, tid=tid+i, cat="launch", name=label,
                           ts=(left-start)/1000, dur=(right-left)/1000))
    meta["clock"].update(epoch_origin="parent_before_posix_spawn",
                         epoch_origin_note="CLOCK_UPTIME_RAW on macOS",
                         parent_start_uptime_raw_ns=start)
    meta["clock"]["epoch_note"] = (
        "Microseconds relative to parent before posix_spawn. Child timestamps "
        "shifted by uptime offset, valid across this run without system sleep. "
        "Spawn call overlaps child. Exit includes trace write and wait4.")
    return doc


def main():
    out, exe, command, *args = sys.argv[1:]
    if command != "run" or any(a.split("=")[0] == "--trace" for a in args):
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory() as d:
        trace = Path(d)/"child.json"
        proc = subprocess.run(["target/launch/parent", exe, command, "--trace",
                               trace, *args], stderr=subprocess.PIPE)
        match = re.search(rb"PARENT (\d+) (\d+) (\d+) \d+ \d+\n\Z", proc.stderr)
        if not match:
            sys.stderr.buffer.write(proc.stderr)
            raise SystemExit(proc.returncode or 1)
        sys.stderr.buffer.write(proc.stderr[:match.start()])
        if trace.is_file():
            doc = merge(json.loads(trace.read_text()), *map(int, match.groups()))
            with open(out, "x") as f:
                json.dump(doc, f, allow_nan=False)
        elif proc.returncode == 0:
            raise SystemExit("missing child trace")
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
