# Compare Lina VM and WebAssembly results

Run `benchmarks/wasm-parity/check.sh` from the repository root with stable
Rust and Node.js 24 or later. Cargo builds the probes against this checkout
using the workspace lockfile. Each probe emits Wasm and a reference result
from the native VM. Node executes the Wasm. The script creates a temporary
output directory and removes it on exit.

The combined suite checks nested bindings, aliasing, traps and debugger
stepping. The floating-point suite checks that unary plus preserves negative
values, including the sign bit of negative zero, while absolute value removes
the sign. The same command runs the numeric collection, shift and remainder
probes, including the remainder proof checks.

Four controls have explicit outcomes in `verdict.mjs`. Two multi-array
broadcasts have no Wasm lowering, one method needs a host import for integer
sum, and applying unary plus to an entire float array is a compile error.
The check fails on unexpected outcomes and on missing or duplicated cases.
When a control gains support, require matching execution and remove its
exception in the same change.

To retain an individual report, use a fresh output directory. For example,

```sh
out=$(mktemp -d)
cargo run --locked -p lina-wasm-parity --bin wasm_float_pos_abs_probe -- --out-dir "$out"
node benchmarks/wasm-parity/wasm_float_pos_abs_run.mjs --dir "$out"
cat "$out/results.json"
```
