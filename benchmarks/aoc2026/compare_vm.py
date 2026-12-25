"""From this directory: python3 -B compare_vm.py OLD_CLI NEW_CLI [TIER_RUNNER]."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import signal
import statistics
import sys
import tempfile

import measure


def main(old, new, tier=None):
    signal.signal(signal.SIGALRM, measure.expired)
    print(json.dumps({name: hashlib.sha256(Path(binary).read_bytes()).hexdigest()
                      for name, binary in [('before', old), ('after', new), ('python', sys.executable)]}))
    if tier:
        print(json.dumps(dict(tier=hashlib.sha256(Path(tier).read_bytes()).hexdigest())))
    with tempfile.TemporaryDirectory() as tmp:
        for day, case in enumerate(measure.large, 1):
            # Keep each timed window well above pipe scheduling noise.
            count = [20, 30, 8][day - 1]
            driver = Path(tmp) / f'run{day:02}.lina'
            shutil.copy(f'day{day:02}.lina', tmp)
            head, body = Path(driver.name).read_text().split('let (first', 1)
            driver.write_text(head + 'print("READY");\nlet input = sys::stdin()!;\n'
                              + f'for _ in 0..{count} {{\nlet (first'
                              + body.replace('sys::stdin()!', 'input') + '}\n')
            py = Path(tmp) / 'reference.py'
            py.write_text(Path('baseline.py').read_text().split('    for answer in solve')[0]
                          + f'    data = sys.stdin.read()\n    for _ in range({count}):\n'
                          + '        for answer in solve(data):\n            print(answer, flush=True)\n')
            commands = {'before': [old, 'run', driver], 'after': [new, 'run', driver],
                        'python': [sys.executable, py, str(day), '--ready']}
            sample = (case[0], ' '.join([case[1]] * count))
            if tier:
                # Vm::compile takes a single source, without file resolution.
                flat = Path(tmp) / 'flat.lina'
                module = f'day{day:02}.lina'
                flat.write_text(driver.read_text().replace(f'use "./{module}";', Path(module).read_text()))
                commands['jit'] = [tier, '--without-ecs', '--mode', 'sync', '--report', flat]
                check = subprocess.run(commands['jit'], input=case[0].encode(), capture_output=True,
                                       timeout=90)
                report = check.stderr.decode()
                if check.returncode or 'failed=0' not in report or ' native_ops=0 ' in report:
                    raise RuntimeError(report[-1000:])
                if check.stdout != ('READY\n' + sample[1].replace(' ', '\n') + '\n').encode():
                    raise RuntimeError('JIT output mismatch', check.stdout[:200])
                print(json.dumps(dict(day=day, report=report)), flush=True)
            times = {name: [] for name in commands}
            for i in range(-1, 2 * len(commands)):
                order = list(commands)
                start = i % len(order)
                for name in order[start:] + order[:start]:
                    ms, _ = measure.trial(commands[name], sample, True)
                    if i >= 0:
                        times[name].append(ms / count)
            print(json.dumps(dict(day=day, repeats=count, load=os.getloadavg()[0], ms=times,
                                  median={k: statistics.median(v) for k, v in times.items()})), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
