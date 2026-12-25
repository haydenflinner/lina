"""Check selective native tiering with standard ECS loaded and generator guards."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile


LOOP = """fn exercise(n: int) -> int {
    let total = 0;
    for i in 0..n { total += i; }
    total
}
print(exercise(200000));
"""
GENERATOR = "subscript upto(n: int) -> int { let c = 0; while c < n { yield c; c += 1; } }"
CALL_GENERATOR = """fn use_gen(n: int) -> int {
    let s = 0;
    for x in upto(n) { s += x; }
    s
}
print(exercise(200000) + use_gen(50));
"""


def parse_report(stderr):
    native = re.search(r' native_ops=(\d+) ', stderr)
    inert = re.search(r' inert=(true|false)\b', stderr)
    inert_bodies = re.search(r' inert_bodies=\[([^\]]*)\]', stderr)
    if not native or not inert or not inert_bodies or ' failed=0 ' not in stderr:
        raise RuntimeError(stderr)
    bodies = [b for b in inert_bodies[1].split(',') if b]
    return int(native[1]), inert[1] == 'true', bodies


def check(runner, path, flags, expected_stdout, expect_inert_bodies):
    result = subprocess.run([runner, *flags, '--mode', 'sync', '--report', path],
                            check=True, capture_output=True, text=True, timeout=60)
    native_ops, inert, inert_bodies = parse_report(result.stderr)
    if result.stdout != expected_stdout or inert or native_ops == 0:
        raise RuntimeError(result.stdout, result.stderr)
    if bool(inert_bodies) != expect_inert_bodies:
        raise RuntimeError(f'unexpected inert_bodies={inert_bodies}: {result.stderr}')
    print(result.stderr.strip())
    return inert_bodies


if __name__ == '__main__':
    runner = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'probe.lina'
        script.write_text(LOOP)
        ecs_inert = check(runner, script, [], '19999900000\n', True)
        check(runner, script, ['--without-ecs'], '19999900000\n', False)

        script.write_text(LOOP + GENERATOR)
        ecs_and_user_inert = check(runner, script, [], '19999900000\n', True)
        if len(ecs_and_user_inert) <= len(ecs_inert):
            raise RuntimeError(f'user generator was not guarded: {ecs_inert} -> {ecs_and_user_inert}')
        user_only_inert = check(runner, script, ['--without-ecs'], '19999900000\n', True)
        if len(user_only_inert) != 1:
            raise RuntimeError(f'expected 1 user generator inert body, got {user_only_inert}')

        # Hot caller actually iterating a generator with standard ECS loaded.
        script.write_text(LOOP.replace('print(exercise(200000));\n', '') + GENERATOR + '\n' + CALL_GENERATOR)
        baseline = subprocess.run([runner, '--mode', 'off', script],
                                  check=True, capture_output=True, text=True, timeout=60)
        if baseline.stdout != '19999901225\n':
            raise RuntimeError(baseline.stdout, baseline.stderr)
        check(runner, script, [], baseline.stdout, True)
