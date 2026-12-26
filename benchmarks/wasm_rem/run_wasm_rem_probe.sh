#!/usr/bin/env bash
# Reproducible runner for the standalone Wasm integer remainder parity probe (#758).
# Uses only minimal --no-default-features rlibs + local Node.js WebAssembly
# (no Wasmtime / polars / burn dev-dependency builds).
#
# Prerequisite (once per target dir, using --no-default-features):
#   CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
#     cargo build --offline --locked --no-default-features \
#       -p lina-wasmgen -p lina-library -p lina-vm --lib -j2
#
# Usage:
#   benchmarks/wasm_rem/run_wasm_rem_probe.sh \
#     [--target-dir DIR] [--out-dir DIR] [--out-json FILE] [--allow-divergence] [--check-proofs]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
OUT_DIR=""
OUT_JSON="$SCRIPT_DIR/fixed_results.json"
ALLOW_DIV=""
CHECK_PROOFS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target-dir) TARGET_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --out-json) OUT_JSON="$2"; shift 2 ;;
    --allow-divergence) ALLOW_DIV="--allow-divergence"; shift ;;
    --check-proofs) CHECK_PROOFS="--check-proofs"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

TMP_OWNED=0
if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lina_wasm_rem.XXXXXX")"
  TMP_OWNED=1
  trap '[[ "$TMP_OWNED" -eq 1 ]] && rm -rf "$OUT_DIR"' EXIT
else
  mkdir -p "$OUT_DIR"
fi

DEPS="$TARGET_DIR/debug/deps"
FP="$TARGET_DIR/debug/.fingerprint"

eval "$(node -e '
const fs = require("fs"), path = require("path");
const deps = process.argv[1], fp = process.argv[2];
function newest(prefix, jsonName) {
  const dirs = fs.readdirSync(fp).filter(d => d.startsWith(prefix + "-"));
  return dirs.map(d => {
    const p = path.join(fp, d, jsonName);
    if (!fs.existsSync(p)) return null;
    const hash = d.slice(prefix.length + 1);
    const rlib = path.join(deps, `lib${jsonName.slice(4, -5)}-${hash}.rlib`);
    if (!fs.existsSync(rlib)) return null;
    const meta = JSON.parse(fs.readFileSync(p, "utf8"));
    const mtime = fs.statSync(rlib).mtimeMs;
    const depMap = Object.fromEntries(meta.deps.map(([, name, , depHash]) => [name, depHash]));
    return { hash, rlib, mtime, depMap };
  }).filter(Boolean).sort((a, b) => b.mtime - a.mtime);
}
const wasm = newest("lina-wasmgen", "lib-lina_wasmgen.json");
const libs = newest("lina-library", "lib-library.json");
const vms = newest("lina-vm", "lib-vm.json");
const comps = newest("lina-compile", "lib-lina_compile.json");
const apis = newest("lina-api", "lib-api.json");
const wp = fs.readdirSync(deps).filter(f => f.startsWith("libwasmparser-") && f.endsWith(".rlib"))
  .map(f => path.join(deps, f)).sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs)[0];

for (const w of wasm) {
  const sh = w.depMap.shared;
  const ch = w.depMap.compile;
  const vm = vms.find(v => v.depMap.compile === ch);
  const api = apis.find(a => a.depMap.shared === sh);
  if (!vm || !api || !wp) continue;
  const candLibs = libs.filter(l => l.depMap.shared === sh);
  const candComps = comps.filter(c => c.depMap.shared === sh);
  for (const lib of candLibs) {
    for (const comp of candComps) {
      console.log(`CANDS+=(${JSON.stringify([w.rlib, vm.rlib, api.rlib, lib.rlib, comp.rlib, wp].join("|"))})`);
    }
  }
}
' "$DEPS" "$FP")"

LINKED=0
for ENTRY in "${CANDS[@]}"; do
  IFS="|" read -r WASMGEN VM API LIB COMP WASMPARSER <<< "$ENTRY"
  if rustc --edition 2024 -L dependency="$DEPS" \
    --extern lina_api="$API" \
    --extern lina_wasmgen="$WASMGEN" \
    --extern lina_library="$LIB" \
    --extern lina_vm="$VM" \
    --extern lina_compile="$COMP" \
    --extern wasmparser="$WASMPARSER" \
    "$SCRIPT_DIR/wasm_rem_probe.rs" -o "$OUT_DIR/wasm_rem_probe" 2>/dev/null; then
    LINKED=1
    break
  fi
done
if [[ "$LINKED" -ne 1 ]]; then
  echo "ERROR: could not link wasm_rem_probe against $DEPS" >&2
  exit 1
fi

perl -e 'alarm 30; exec @ARGV' "$OUT_DIR/wasm_rem_probe" --out-dir "$OUT_DIR/art" $CHECK_PROOFS
perl -e 'alarm 20; exec @ARGV' node "$SCRIPT_DIR/wasm_rem_run.mjs" --dir "$OUT_DIR/art" $ALLOW_DIV
cp "$OUT_DIR/art/results.json" "$OUT_JSON"
echo "Saved results to $OUT_JSON"
