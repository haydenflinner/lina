#!/usr/bin/env python3
"""run_jit_table.py — wall/CPU timing matrix for interpreter, adaptive tier,
synchronous tier lanes.

Method: one warmup process per implementation, then N round-robin timed
processes per implementation. Every process is fresh (no cross-run module or
tier cache); stdout must match exactly within a workload. Wall time is
perf_counter around the child. CPU time is the child portion of
resource.getrusage(RUSAGE_CHILDREN), so a compile thread's CPU is charged to
the run that spawned it. Tier telemetry is read from stderr only, never from
stdout, so checksums stay comparable.
"""
import argparse, hashlib, json, os, platform, re, resource, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
MIM = os.path.join(HERE, '..', 'target', 'release', 'mimas-tier-runner')
TIER = os.path.join(HERE, '..', 'target', 'release', 'mimas-tier-runner')
PLIRON = os.path.abspath(os.path.join(HERE, '..', '..', 'tools', 'pliron-mimas', 'target', 'release', 'pliron-mimas'))

def lina_impls(script):
    return [
        ('lina-interp', [MIM, '--mode', 'off', script]),
        ('lina-tier-async', [TIER, '--mode', 'async', '--report', script]),
        ('lina-tier-async-speed', ['env', 'MIMAS_TIER_OPT_LEVEL=speed', TIER, '--mode', 'async', '--report', script]),
        ('lina-tier-sync', [TIER, '--mode', 'sync', '--report', script]),
        ('lina-aot', [PLIRON, '--aot-run', script]),
    ]

BENCHES = {
    'original': [
        ('fib_rec', lina_impls('fib_rec/fib_rec.mim') + [
            ('c', ['bin/fib_rec-c']),
            ('c++', ['bin/fib_rec-cpp']),
            ('rust', ['bin/fib_rec-rs']),
            ('python', ['python3', 'fib_rec/fib_rec.py']),
        ]),
        ('fib_rec_work', lina_impls('fib_rec/fib_rec_work.mim') + [
            ('c', ['bin/fib_rec_work-c']),
            ('c++', ['bin/fib_rec_work-cpp']),
            ('rust', ['bin/fib_rec_work-rs']),
            ('python', ['python3', 'fib_rec/fib_rec_work.py']),
        ]),
        ('fib_iter', lina_impls('fib_iter/fib_iter.mim') + [
            ('c', ['bin/fib_iter-c']),
            ('c++', ['bin/fib_iter-cpp']),
            ('rust', ['bin/fib_iter-rs']),
            ('python', ['python3', 'fib_iter/fib_iter.py']),
        ]),
        ('trips_query', lina_impls('trips_query/trips_query.mim') + [
            ('c', ['bin/trips_query-c']),
            ('c++', ['bin/trips_query-cpp']),
            ('rust', ['bin/trips_query-rs']),
            ('python', ['python3', 'trips_query/trips_query.py']),
        ]),
    ],
    'long': [
        ('fib_rec_long', lina_impls('fib_rec/fib_rec_long.mim')),
        ('fib_iter_long', lina_impls('fib_iter/fib_iter_long.mim')),
        ('trips_query_long', lina_impls('trips_query/trips_query_long.mim')),
    ],
}

def cpu_now():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime

def run(cmd):
    c0 = cpu_now()
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    cpu = cpu_now() - c0
    return {
        'wall_ms': wall * 1000.0,
        'cpu_ms': cpu * 1000.0,
        'code': p.returncode,
        'stdout': p.stdout.strip(),
        'stderr': p.stderr,
    }

def tier_report(stderr):
    line = ''
    for l in stderr.splitlines():
        if l.startswith('tier-report '):
            line = l
    if not line:
        return {}
    out = {}
    head = line.split(' bodies=[', 1)[0]
    for k, v in re.findall(r'([A-Za-z_]+)=([-+0-9.]+)', head):
        try: out[k] = float(v)
        except ValueError: pass
    if 'compile_ms' in out:
        out['compile_ms_total'] = out['compile_ms']
    return out

def one_matrix(args):
    rows = []
    selected = set(args.impls.split(',')) if args.impls else None
    for bench, impls in BENCHES[args.suite]:
        if args.bench and bench != args.bench:
            continue
        impls = [(n,c) for n,c in impls if selected is None or n in selected]
        if not impls: continue
        print(f'== {bench} ==', flush=True)
        expected = None
        bench_rows = []
        # warmups first: one fresh process for every implementation
        warmups = {}
        for name, cmd in impls:
            r = run(cmd)
            warmups[name] = r
            if r['code'] != 0:
                print(f'  {name:16s} warmup FAILED: {r["stderr"].strip()[:160]}', flush=True)
        impls = [(n,c) for n,c in impls if warmups[n]['code'] == 0]
        if impls:
            expected = warmups[impls[0][0]]['stdout']
            for name, _ in impls:
                if warmups[name]['stdout'] != expected:
                    print(f'  {name:16s} OUTPUT MISMATCH in warmup', flush=True)
        data = {name: {'wall_ms': [], 'cpu_ms': [], 'reports': [], 'cmd': cmd} for name, cmd in impls}
        for rnd in range(args.n):
            for name, cmd in impls:
                r = run(cmd)
                if r['code'] != 0:
                    print(f'  {name:16s} run {rnd+1} FAILED: {r["stderr"].strip()[:160]}', flush=True)
                    continue
                if expected is not None and r['stdout'] != expected:
                    print(f'  {name:16s} run {rnd+1} OUTPUT MISMATCH', flush=True)
                    continue
                data[name]['wall_ms'].append(r['wall_ms'])
                data[name]['cpu_ms'].append(r['cpu_ms'])
                data[name]['reports'].append(tier_report(r['stderr']))
        for name, cmd in impls:
            d = data[name]
            if not d['wall_ms']:
                print(f'  {name:16s} no verified timed runs', flush=True)
                continue
            wall_best = min(d['wall_ms']); wall_mean = statistics.mean(d['wall_ms'])
            cpu_best = min(d['cpu_ms']); cpu_mean = statistics.mean(d['cpu_ms'])
            reps = [r for r in d['reports'] if r]
            rep = reps[d['wall_ms'].index(wall_best)] if len(reps) == len(d['wall_ms']) and reps else (reps[-1] if reps else {})
            row = {
                'bench': bench, 'impl': name, 'cmd': cmd,
                'wall_ms': d['wall_ms'], 'cpu_ms': d['cpu_ms'],
                'wall_best_ms': wall_best, 'wall_mean_ms': wall_mean,
                'cpu_best_ms': cpu_best, 'cpu_mean_ms': cpu_mean,
                'report_best': rep, 'warmup': {k: warmups[name][k] for k in ('wall_ms','cpu_ms','code')},
                'stdout_sha256': hashlib.sha256((warmups[name]['stdout'] + '\n').encode()).hexdigest(),
                'stdout_len': len(warmups[name]['stdout']),
            }
            rows.append(row); bench_rows.append(row)
            detail = ''
            if rep:
                detail = '  ' + ' '.join(f'{k}={v:g}' for k,v in rep.items() if k in ('compiled','requests','compile_ms_total','interpreted_ops','native_ops','upfront_compile_ms'))
            print(f'  {name:16s} wall best {wall_best:8.1f} ms mean {wall_mean:8.1f} ms | cpu best {cpu_best:8.1f} ms mean {cpu_mean:8.1f} ms{detail}', flush=True)
        base = next((r for r in bench_rows if r['impl'] == 'lina-interp'), None)
        if base:
            for r in bench_rows:
                r['speedup_vs_interp'] = base['wall_best_ms'] / r['wall_best_ms']
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', choices=sorted(BENCHES), default='original')
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--impls', default='')
    ap.add_argument('--bench', default='')
    ap.add_argument('--output', default='')
    args = ap.parse_args()
    rows = one_matrix(args)
    doc = {
        'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'host': platform.platform(),
        'mimas_revision': subprocess.run(['git','-C',HERE,'rev-parse','HEAD'], capture_output=True, text=True).stdout.strip(),
        'machine': platform.machine(),
        'loadavg_start': list(os.getloadavg()) if hasattr(os, 'getloadavg') else None,
        'suite': args.suite,
        'n': args.n,
        'method': 'fresh process per run; one warmup process per implementation; round-robin timing; exact stdout checksum; wall=perf_counter; cpu=RUSAGE_CHILDREN delta',
        'rows': rows,
    }
    out = args.output or os.path.join(HERE, f'jit-table-{args.suite}-{time.strftime("%H%M%S")}.json')
    with open(out, 'w') as f:
        json.dump(doc, f, indent=2)
    print(f'wrote {out}')

if __name__ == '__main__':
    main()
