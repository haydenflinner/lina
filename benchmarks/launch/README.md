# Measuring Lina process launch on macOS arm64

These are development probes. No instrumentation is installed into the shipped CLI.
Run from the repository root, on the baseline plus this benchmark commit.
Use the workspace build lock for compilation and take the shared timing lock
before the build lock for measurements. Set DSA_LOCK_DISKPRUNE=/usr/bin/false.

```sh
sh benchmarks/launch/build.sh
python3 -B benchmarks/launch/measure.py target/launch/session
python3 -B benchmarks/launch/export.py target/launch/session/raw.json target/launch/phases.json
```

The build script archives HEAD to a fresh ignored directory, builds the stock
CLI, adds probes there, then rebuilds. It expects the baseline CLI source shape.
The native parent uses posix_spawn and wait4. All marks use CLOCK_UPTIME_RAW.
The probe timestamps its first executable initializer and entry to Rust main.
The harness checks the first initializer address against the linker output.
Launch phases tile each measured lifetime. Spawn itself can overlap the child.
The parent excludes Python setup, pipe creation and parent teardown. Do not
subtract these medians from a separately timed Python subprocess benchmark.

The export picks a real observation closest to the median for each workload.
Each process has its own time origin. A separate command can put a #670
compiler trace and parent launch boundaries on one timeline. Set TRACED_LINA
to the path of the tracing CLI, which is from a separate branch.

```sh
python3 -B benchmarks/launch/correlate.py target/launch/combined.json "$TRACED_LINA" run -e 'print(1)'
```

Use a new output path. The child recorder starts after argv inspection.
The parent aligns that epoch using the child's uptime metadata. Avoid system
sleep during capture. The tail includes trace serialization and scheduler delay.
The two modes use separate binaries. The combined trace cannot show the
initializer marker from the probe.

## Results on 25 December 2026

Apple M3 Max, b4eecab, release without default features, LTO off, debug 0.
The first measurements used a preserved stock binary with SHA-256 prefix
92dca13a and a separate Cargo build of the instrumented copy (09052154).
Each run kept 30 rounds after two warmups, with seed 672 and exact stdout
checks. The raw JSONL records include the warmups. Times below are median ms.
Load varied significantly. Compare within runs. Medians need not add up.

| Print 1 | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| Stock wall | 17.530 | 18.415 | 24.764 |
| Probe wall | 17.657 | 18.602 | 24.939 |
| Parent launch to first initializer | 2.594 | 2.705 | 4.493 |
| Initializers and runtime up to main | 0.151 | 0.151 | 0.165 |
| Hook, arguments and flags | 0.117 | 0.125 | 0.134 |
| Dispatch | 13.296 | 13.636 | 17.445 |
| Diagnostic write, exit and wait4 | 1.604 | 1.666 | 2.238 |

All 1,923 executable init addresses in the stock binary matched library
constructor symbols (dyld_info -inits and nm -n). The interval containing them
also includes Rust startup. The earlier interval includes kernel work,
scheduling, binary loading, fixups and system library initialization.
DYLD_PRINT_STATISTICS did not provide an independent breakdown here.

Small C controls linked to libSystem alone or with libiconv showed no
consistent extra cost from libiconv (run 1 +28 microseconds to main, run 2
-114 microseconds). Run 3 added a 31 MiB untouched payload to the libiconv
control. Time to main was 3.507 ms vs 3.243 ms without padding. This tests
mapping an inert payload, not touching every page or decoding a compiler image.
The first explicit 64-byte malloc in the controls took 0.21–0.25 microseconds
including clock overhead. The runtime may have initialized malloc earlier.
This does not measure the allocator's total initialization cost.

Do not infer the cause of first-launch delays from these clocks. No cache
flush was performed. The first traced launch of a separate freshly copied
CLI took 624 ms, of which 599 ms preceded the trace anchor. Warm launches
are far shorter. Keep first-run latency separate from compiler measurements.
