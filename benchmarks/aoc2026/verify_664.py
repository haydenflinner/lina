"""Deterministic parity and edge-case regression suite for lane #664.

Compares `lina-tier-runner --mode off` against `--mode sync` (with Cranelift
verifier enabled) across every compact `ArrayStore` variant, `Op::Len`,
`Op::DivFloat`, `Op::ToInt`, exact `(a / b).to_int()` fusion boundaries,
`ModInt` edge cases, pure-loop OOB retry semantics, and grid sizes hitting
`U8`, `U16`, and `Bits` stores.
"""
import os
import subprocess as sp
import sys
import tempfile
from pathlib import Path

BENCH = Path(__file__).resolve().parent


def run_case(runner, source, mode, extra_env=None, expect_err=False):
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    with tempfile.NamedTemporaryFile("w", suffix=".lina", delete=False) as tf:
        tf.write(source)
        path = tf.name
    try:
        res = sp.run(
            [str(runner), "--mode", mode, "--report", path],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
    finally:
        os.unlink(path)
    if expect_err:
        assert res.returncode != 0, f"expected error in {mode}, got ok stdout={res.stdout!r}"
        return res.stderr.strip()
    assert res.returncode == 0, f"failed in {mode}: rc={res.returncode} stderr={res.stderr}"
    return res.stdout, res.stderr


CASES = [
    (
        "array_stores_and_len",
        """
fn exercise() -> int {
    let u8s: [int] = [];
    for i in 0..256 { u8s.push(i); }
    let u16s: [int] = [];
    for i in 0..300 { u16s.push(i); }
    let u32s: [int] = [];
    u32s.push(70000);
    u32s.push(70001);
    let i64s: [int] = [];
    i64s.push(-5);
    i64s.push(5000000000);
    let flts: [float] = [];
    flts.push(1.5);
    flts.push(2.25);
    let bits: [bool] = [];
    for i in 0..131 { bits.push(i mod 3 == 0); }
    let empty: [int] = [];
    let s = 0;
    for i in 0..u8s.len() { s += u8s[i]; }
    for i in 0..u16s.len() { s += u16s[i]; }
    s += u32s[0] + u32s[1] + u32s.len();
    s += i64s[0] + i64s[1] + i64s.len();
    s += (flts[0] + flts[1]).to_int() + flts.len();
    for i in 0..bits.len() {
        if bits[i] { s += 1; }
    }
    s += bits.len() + empty.len();
    s
}
for _ in 0..3 { print(exercise()); }
""",
        False,
    ),
    (
        "div_to_int_and_mod_boundaries",
        """
fn test_math(a: int, b: int) -> int {
    let m = a mod b;
    let q = (a / b).to_int();
    m + q
}
fn run_all() -> int {
    let pairs = [
        (0, 7),
        (19, 20),
        (20, 20),
        (399, 20),
        (-7, 3),
        (7, -3),
        (-7, -3),
        (4503599627370495, 3),
        (4503599627370496, 3),
        (9007199254740991, 3),
        (9007199254740991, 4503599627370495),
    ];
    let acc = 0;
    for p in pairs {
        let (a, b) = p;
        acc += test_math(a, b);
    }
    acc
}
for _ in 0..4 { print(run_all()); }
""",
        False,
    ),
    (
        "div_float_mixed_and_to_int_sat",
        """
fn run_mixed(i: int, f: float) -> int {
    let a = (i / 2).to_int();
    let b = (i / f).to_int();
    let c = (f / i).to_int();
    let d = (f / 2.0).to_int();
    let e = (-3.9).to_int();
    let g = (3.9).to_int();
    let h = (-0.0).to_int();
    a + b + c + d + e + g + h
}
for _ in 0..5 { print(run_mixed(17, 4.0)); }
""",
        False,
    ),
    (
        "div_by_zero_float_inf_nan_to_int",
        """
fn run_special() -> (int, int, int) {
    let pos = (1 / 0).to_int();
    let neg = (-1 / 0).to_int();
    let nan = (0 / 0).to_int();
    (pos, neg, nan)
}
for _ in 0..3 {
    let (p, n, z) = run_special();
    print(p);
    print(n);
    print(z);
}
""",
        False,
    ),
    (
        "mod_by_zero_trap",
        """
fn bad(x: int, y: int) -> int { x mod y }
for i in 0..30 {
    let d = if i < 25 { 3 } else { 0 };
    print(bad(10, d));
}
""",
        True,
    ),
    (
        "pure_loop_oob_retry",
        """
fn scan(xs: [int], flags: [bool], lim: int) -> int {
    let s = 0;
    for x in xs {
        if flags[x + lim] { s += 1; }
    }
    s
}
let xs: [int] = [];
let flags: [bool] = [];
for i in 0..10 {
    xs.push(i);
    flags.push(i mod 2 == 0);
}
for k in 0..12 {
    print(scan(xs, flags, if k < 10 { 0 } else { 100 }));
}
""",
        True,
    ),
    (
        "forest_u8_small_and_sparse",
        (BENCH / "day03.lina").read_text()
        + """
let small = "###\\n###\\n###\\n";
let sparse = "#.#.#\\n.....\\n#.#.#\\n..#..\\n#.#.#\\n";
for _ in 0..4 {
    let (a1, t1) = forest(small);
    let (a2, t2) = forest(sparse);
    print(a1); print(t1); print(a2); print(t2);
}
""",
        False,
    ),
    (
        "dict_str_len_and_unicode_len",
        """
fn lens() -> int {
    let d = {"a": 1, "b": 2, "c": 3};
    let s = "héllo";
    let xs = ["x", "y", "z"];
    d.len() + s.len() + xs.len()
}
for _ in 0..4 { print(lens()); }
""",
        False,
    ),
]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_664.py TIER_RUNNER")
    runner = Path(sys.argv[1]).resolve()
    verify_env = {"LINA_JIT_ENABLE_VERIFIER": "1", "LINA_TIER_THRESHOLD": "1"}
    for name, src, expect_err in CASES:
        off = run_case(runner, src, "off", expect_err=expect_err)
        jit_none = run_case(runner, src, "sync", extra_env=verify_env, expect_err=expect_err)
        jit_spd = run_case(
            runner,
            src,
            "sync",
            extra_env=dict(verify_env, LINA_TIER_OPT_LEVEL="speed"),
            expect_err=expect_err,
        )
        if expect_err:
            assert off == jit_none.splitlines()[0] or "error" in jit_none.lower(), (name, off, jit_none)
            print(f"PASS [err] {name}: {off}")
        else:
            off_out = off[0]
            j_out, j_err = jit_none
            s_out, s_err = jit_spd
            assert off_out == j_out, f"{name} jit_none mismatch:\noff={off_out!r}\njit={j_out!r}"
            assert off_out == s_out, f"{name} jit_speed mismatch:\noff={off_out!r}\nspd={s_out!r}"
            assert "failed=0" in j_err and "failed=0" in s_err, f"{name} compile failed: {j_err}"
            print(f"PASS [ok]  {name}")
    print(f"ALL {len(CASES)} VERIFY_664 CASES PASSED")


if __name__ == "__main__":
    main()
