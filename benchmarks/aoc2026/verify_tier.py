"""Check that the tier benchmark actually compiles and still guards generators."""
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


def check(runner, path, flags, inert):
    result = subprocess.run([runner, *flags, '--mode', 'sync', '--report', path],
                            check=True, capture_output=True, text=True, timeout=60)
    native = re.search(r' native_ops=(\d+) ', result.stderr)
    if (result.stdout != '19999900000\n' or not native or ' failed=0 ' not in result.stderr
            or (int(native[1]) == 0) != inert
            or f'inert={str(inert).lower()}' not in result.stderr):
        raise RuntimeError(result.stdout, result.stderr)
    print(result.stderr.strip())


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'probe.lina'
        script.write_text(LOOP)
        check(sys.argv[1], script, [], True)
        check(sys.argv[1], script, ['--without-ecs'], False)
        script.write_text(LOOP + GENERATOR)
        check(sys.argv[1], script, ['--without-ecs'], True)
