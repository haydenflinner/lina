#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
node --test verdict.test.mjs
outputs="$(mktemp -d "${TMPDIR:-/tmp}/lina-parity.XXXXXXXX")"
trap 'rm -rf "$outputs"' EXIT
compare() {
  local suite=$1 runner=$2
  shift 2
  cargo run --locked -p lina-wasm-parity --bin "${suite}_probe" -- --out-dir "$outputs/$suite" "$@"
  node "$runner/${suite}_run.mjs" --dir "$outputs/$suite"
}
compare wasm_combined .
compare wasm_float_pos_abs .
compare wasm_exec ../numeric_collect
compare wasm_shift ../wasm_shifts
compare wasm_rem ../wasm_rem --check-proofs
