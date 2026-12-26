"""Check selective native tiering with lazy/eager stdlib and generator guards."""
import os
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
REACHABLE_ECS_GEN = """use std::ecs::*;
struct P { x: int }
fn exercise(n: int) -> int {
    let total = 0;
    for i in 0..n { total += i; }
    total
}
let w = World::new().spawn(P { x = 1 }).spawn(P { x = 5 });
let ps = w.column<P>();
let s = 0;
for p in ps.live { s += p.x; }
print(exercise(200000) + s);
"""


def parse_report(stderr):
    native = re.search(r' native_ops=(\d+) ', stderr)
    inert = re.search(r' inert=(true|false)\b', stderr)
    inert_bodies = re.search(r' inert_bodies=\[([^\]]*)\]', stderr)
    if not native or not inert or not inert_bodies or ' failed=0 ' not in stderr:
        raise RuntimeError(stderr)
    bodies = [b for b in inert_bodies[1].split(',') if b]
    return int(native[1]), inert[1] == 'true', bodies


def check(runner, path, flags, expected_stdout, expect_inert_bodies, env=None):
    result = subprocess.run([runner, *flags, '--mode', 'sync', '--report', path],
                            check=True, capture_output=True, text=True, timeout=60, env=env)
    native_ops, inert, inert_bodies = parse_report(result.stderr)
    if result.stdout != expected_stdout or inert or native_ops == 0:
        raise RuntimeError(result.stdout, result.stderr)
    if bool(inert_bodies) != expect_inert_bodies:
        raise RuntimeError(f'unexpected inert_bodies={inert_bodies}: {result.stderr}')
    print(result.stderr.strip())
    return inert_bodies


if __name__ == '__main__':
    runner = sys.argv[1]
    eager_env = os.environ.copy()
    eager_env['LINA_LAZY_STD'] = '0'
    lazy_env = os.environ.copy()
    lazy_env.pop('LINA_LAZY_STD', None)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'probe.lina'
        script.write_text(LOOP)
        # Under demand-driven stdlib (#658), unused ECS generators are not even
        # lowered; under eager stdlib (LINA_LAZY_STD=0) they remain guarded.
        check(runner, script, [], '19999900000\n', False, env=lazy_env)
        ecs_inert = check(runner, script, [], '19999900000\n', True, env=eager_env)
        check(runner, script, ['--without-ecs'], '19999900000\n', False, env=eager_env)

        # Uncalled user generator stays guarded in both lazy and eager modes.
        script.write_text(LOOP + GENERATOR)
        lazy_user = check(runner, script, [], '19999900000\n', True, env=lazy_env)
        if len(lazy_user) != 1:
            raise RuntimeError(f'expected 1 lazy user generator inert body, got {lazy_user}')
        ecs_and_user_inert = check(runner, script, [], '19999900000\n', True, env=eager_env)
        if len(ecs_and_user_inert) <= len(ecs_inert):
            raise RuntimeError(f'user generator was not guarded: {ecs_inert} -> {ecs_and_user_inert}')
        user_only_inert = check(runner, script, ['--without-ecs'], '19999900000\n', True, env=eager_env)
        if len(user_only_inert) != 1:
            raise RuntimeError(f'expected 1 user generator inert body, got {user_only_inert}')

        # Hot caller iterating a user generator under default lazy mode.
        script.write_text(LOOP.replace('print(exercise(200000));\n', '') + GENERATOR + '\n' + CALL_GENERATOR)
        baseline = subprocess.run([runner, '--mode', 'off', script],
                                  check=True, capture_output=True, text=True, timeout=60, env=lazy_env)
        if baseline.stdout != '19999901225\n':
            raise RuntimeError(baseline.stdout, baseline.stderr)
        check(runner, script, [], baseline.stdout, True, env=lazy_env)

        # Reachable std::ecs generator (`Column::live`) MUST be present and
        # guarded in inert_bodies even with demand-driven stdlib enabled, while
        # the hot non-generator loop still JIT-compiles.
        script.write_text(REACHABLE_ECS_GEN)
        ecs_base = subprocess.run([runner, '--mode', 'off', script],
                                  check=True, capture_output=True, text=True, timeout=60, env=lazy_env)
        if ecs_base.stdout != '19999900006\n':
            raise RuntimeError(ecs_base.stdout, ecs_base.stderr)
        check(runner, script, [], ecs_base.stdout, True, env=lazy_env)
        check(runner, script, [], ecs_base.stdout, True, env=eager_env)
