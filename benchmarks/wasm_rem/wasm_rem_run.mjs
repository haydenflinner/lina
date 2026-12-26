#!/usr/bin/env node
// Executes emitted Wasm modules from wasm_rem_probe.rs via Node's built-in
// WebAssembly API under strict import enforcement (zero silent stubs) and
// compares actual integer remainder outputs and trap behavior against the
// matched native VM oracle (#758).
//
// Pass --allow-divergence only when capturing pre-fix baseline evidence so the
// runner records every divergent output instead of exiting non-zero.

import fs from "node:fs";
import path from "node:path";

const TAG_ARRAY = 1;
const RAISED_NONE = 0;

const args = process.argv.slice(2);
const dirIdx = args.indexOf("--dir");
if (dirIdx === -1 || !args[dirIdx + 1]) {
  console.error("Usage: node wasm_rem_run.mjs --dir <artifact-dir> [--allow-divergence]");
  process.exit(2);
}
const artDir = args[dirIdx + 1];
const allowDivergence = args.includes("--allow-divergence");

const manifest = JSON.parse(
  fs.readFileSync(path.join(artDir, "manifest.json"), "utf8"),
);

function readWasmIntArray(memory, wordPtr) {
  const ptr = Number(BigInt.asUintN(32, wordPtr));
  const dv = new DataView(memory.buffer);
  if (ptr === 0 || ptr + 16 > dv.byteLength) {
    throw new Error(`invalid array pointer ${ptr} (mem=${dv.byteLength})`);
  }
  const tag = dv.getUint32(ptr + 0, true);
  if (tag !== TAG_ARRAY) {
    throw new Error(`expected TAG_ARRAY (${TAG_ARRAY}) at ${ptr}, found tag=${tag}`);
  }
  const dataPtr = dv.getUint32(ptr + 4, true);
  const len = dv.getUint32(ptr + 8, true);
  const cap = dv.getUint32(ptr + 12, true);
  if (len > cap) {
    throw new Error(`corrupt array header at ${ptr}: len=${len} > cap=${cap}`);
  }
  const out = [];
  for (let i = 0; i < len; i++) {
    const off = dataPtr + i * 8;
    if (off + 8 > dv.byteLength) {
      throw new Error(`array element ${i} out of linear memory bounds (${off})`);
    }
    out.push(dv.getBigInt64(off, true).toString());
  }
  return out;
}

function compareIntArrays(got, want, label) {
  if (got.length !== want.length) {
    return `${label}: length mismatch got=${got.length} want=${want.length}`;
  }
  for (let i = 0; i < want.length; i++) {
    if (got[i] !== want[i]) {
      return `${label}[${i}]: got=${got[i]} want=${want[i]}`;
    }
  }
  return null;
}

function instantiateStrict(bytes, echoesOut) {
  const mod = new WebAssembly.Module(bytes);
  const env = {};
  const importSummary = [];
  for (const imp of WebAssembly.Module.imports(mod)) {
    if (imp.module !== "env") {
      throw new Error(`unexpected import module "${imp.module}" for "${imp.name}"`);
    }
    if (imp.kind === "global") {
      if (imp.name === "__pause") {
        env[imp.name] = new WebAssembly.Global({ value: "i32", mutable: true }, 0);
        importSummary.push(`global:${imp.name}`);
      } else if (imp.name === "__fuel") {
        env[imp.name] = new WebAssembly.Global({ value: "i64", mutable: true }, 0n);
        importSummary.push(`global:${imp.name}`);
      } else {
        throw new Error(`unexpected global import env.${imp.name}`);
      }
      continue;
    }
    if (imp.kind !== "function") {
      throw new Error(`unexpected import kind "${imp.kind}" for env.${imp.name}`);
    }
    const m = /^n(\d+)_([ifbw]*)_([ifbwv])$/.exec(imp.name);
    if (!m) {
      throw new Error(`unexpected function import name env.${imp.name}`);
    }
    const nid = Number(m[1]);
    const paramCodes = m[2];
    const retCode = m[3];
    const nativeName = manifest.native_names[String(nid)];
    if (!nativeName) {
      throw new Error(`unknown native id ${nid} in import env.${imp.name}`);
    }
    if (nid === manifest.echo_id) {
      importSummary.push(`echo:${imp.name}`);
      env[imp.name] = (...p) => {
        if (paramCodes[0] !== "i" && paramCodes[0] !== "w") {
          throw new Error(`int echo received unexpected param encoding '${paramCodes[0]}'`);
        }
        echoesOut.push(BigInt.asIntN(64, p[0]).toString());
        if (retCode === "v") return undefined;
        return p[0];
      };
      continue;
    }
    const mustNeverCall = new Set([
      "__contract_fail",
      "float::abs",
      "float::min",
      "float::max",
      "float::floor",
      "float::clamp",
      "float::to",
      "float::to_int",
    ]);
    if (mustNeverCall.has(nativeName)) {
      importSummary.push(`unused-decl:${nativeName}:${imp.name}`);
      env[imp.name] = () => {
        throw new Error(`forbidden runtime call to ${nativeName} (env.${imp.name})`);
      };
      continue;
    }
    throw new Error(`unexpected/unsupported native import env.${imp.name} (${nativeName})`);
  }
  const inst = new WebAssembly.Instance(mod, { env });
  return { inst, importSummary };
}

let passed = 0;
let diverged = 0;
const reportRows = [];

for (const c of manifest.cases) {
  const bytes = fs.readFileSync(path.join(artDir, c.wasm_file));
  if (c.kind === "value") {
    try {
      const echoes = [];
      const { inst, importSummary } = instantiateStrict(bytes, echoes);
      inst.exports[c.emit_all_export]();
      const raisedK = inst.exports.__raised_k.value;
      const catching = inst.exports.__catching.value;
      if (raisedK !== RAISED_NONE || catching !== 0) {
        throw new Error(`dirty raise state after emit_all: __raised_k=${raisedK} __catching=${catching}`);
      }
      const echoErr = compareIntArrays(echoes, c.expected, "echo");
      if (echoErr) throw new Error(echoErr);

      const { inst: inst2 } = instantiateStrict(bytes, []);
      const arrWord = inst2.exports[c.run_case_export]();
      const memArr = readWasmIntArray(inst2.exports.memory, arrWord);
      const memErr = compareIntArrays(memArr, c.expected, "memory_array");
      if (memErr) throw new Error(memErr);

      passed++;
      reportRows.push({
        name: c.name,
        category: c.category,
        kind: "value",
        status: "PASS",
        bulk_eval_in_ir: c.bulk_eval_in_ir,
        proved_mods_in_ir: c.proved_mods_in_ir,
        wasm_bytes: c.wasm_bytes,
        elements: c.expected.length,
        imports: importSummary,
        sample_values: memArr.slice(0, 8),
      });
      console.log(
        `PASS     [value] ${c.name}: ${c.expected.length} elems bit-exact (echo + TAG_ARRAY), bulk=${c.bulk_eval_in_ir}, proved_mods=${c.proved_mods_in_ir}`,
      );
    } catch (err) {
      diverged++;
      reportRows.push({
        name: c.name,
        category: c.category,
        kind: "value",
        status: "DIVERGED",
        bulk_eval_in_ir: c.bulk_eval_in_ir,
        proved_mods_in_ir: c.proved_mods_in_ir,
        wasm_bytes: c.wasm_bytes,
        error: String(err?.message || err),
      });
      console.error(`DIVERGED [value] ${c.name}: ${err?.message || err}`);
    }
  } else if (c.kind === "trap") {
    try {
      const { inst, importSummary } = instantiateStrict(bytes, []);
      let trapped = null;
      let returnedVal = null;
      try {
        const arrWord = inst.exports[c.run_case_export]();
        returnedVal = readWasmIntArray(inst.exports.memory, arrWord);
      } catch (trapErr) {
        trapped = String(trapErr?.message || trapErr);
      }

      let scalarTrapped = null;
      let scalarReturnedVal = null;
      if (c.scalar_control_export) {
        const { inst: instS } = instantiateStrict(bytes, []);
        try {
          const arrWord = instS.exports[c.scalar_control_export]();
          scalarReturnedVal = readWasmIntArray(instS.exports.memory, arrWord);
        } catch (trapErr) {
          scalarTrapped = String(trapErr?.message || trapErr);
        }
      }

      let prefixTrapped = null;
      let observedEchoes = null;
      if (c.emit_all_export && c.expected_prefix_echoes.length > 0) {
        observedEchoes = [];
        const { inst: instE } = instantiateStrict(bytes, observedEchoes);
        try {
          instE.exports[c.emit_all_export]();
        } catch (trapErr) {
          prefixTrapped = String(trapErr?.message || trapErr);
        }
      }

      const problems = [];
      if (!c.vm_matches_needle) {
        problems.push(
          `VM error "${c.vm_error}" did not match expected needle "${c.expected_vm_needle}" (proved_mods=${c.proved_mods_in_ir})`,
        );
      }
      if (!trapped) {
        problems.push(
          `${c.run_case_export}() returned ${JSON.stringify(returnedVal)} instead of trapping (VM: ${c.vm_error}, proved_mods=${c.proved_mods_in_ir})`,
        );
      }
      if (c.scalar_control_export && !scalarTrapped) {
        problems.push(
          `scalar_control ${c.scalar_control_export}() returned ${JSON.stringify(scalarReturnedVal)} instead of trapping`,
        );
      }
      if (observedEchoes !== null) {
        if (!prefixTrapped) {
          problems.push(
            `emit_all returned normally with echoes ${JSON.stringify(observedEchoes)} instead of trapping after ${JSON.stringify(c.expected_prefix_echoes)}`,
          );
        } else {
          const preErr = compareIntArrays(observedEchoes, c.expected_prefix_echoes, "prefix_echoes");
          if (preErr) problems.push(preErr);
        }
      }

      if (problems.length > 0) {
        diverged++;
        reportRows.push({
          name: c.name,
          category: c.category,
          kind: "trap",
          status: "DIVERGED",
          bulk_eval_in_ir: c.bulk_eval_in_ir,
          proved_mods_in_ir: c.proved_mods_in_ir,
          wasm_bytes: c.wasm_bytes,
          vm_error: c.vm_error,
          vm_matches_needle: c.vm_matches_needle,
          wasm_trap: trapped,
          wasm_returned: returnedVal,
          scalar_control_trap: scalarTrapped,
          scalar_control_returned: scalarReturnedVal,
          observed_prefix_echoes: observedEchoes,
          problems,
          imports: importSummary,
        });
        console.log(`DIVERGED [trap]  ${c.name}: ${problems.join("; ")}`);
      } else {
        passed++;
        reportRows.push({
          name: c.name,
          category: c.category,
          kind: "trap",
          status: "PASS",
          bulk_eval_in_ir: c.bulk_eval_in_ir,
          proved_mods_in_ir: c.proved_mods_in_ir,
          wasm_bytes: c.wasm_bytes,
          vm_error: c.vm_error,
          vm_matches_needle: c.vm_matches_needle,
          wasm_trap: trapped,
          scalar_control_trap: scalarTrapped,
          observed_prefix_echoes: observedEchoes,
          imports: importSummary,
        });
        console.log(
          `PASS     [trap]  ${c.name}: Wasm trapped (${trapped}) matching VM (${c.vm_error}), bulk=${c.bulk_eval_in_ir}, proved_mods=${c.proved_mods_in_ir}`,
        );
      }
    } catch (err) {
      diverged++;
      reportRows.push({
        name: c.name,
        category: c.category,
        kind: "trap",
        status: "ERROR",
        error: String(err?.stack || err),
      });
      console.error(`ERROR    [trap]  ${c.name}: ${err?.message || err}`);
    }
  }
}

let strictImportGuardOk = false;
try {
  const bogus = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7e, 0x01, 0x7e,
    0x02, 0x13, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x0b,
    0x6e, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x5f, 0x69, 0x5f, 0x69, 0x00, 0x00,
  ]);
  instantiateStrict(bogus, []);
} catch (e) {
  if (String(e.message).includes("unknown native id 999999")) {
    strictImportGuardOk = true;
  }
}
if (!strictImportGuardOk) {
  diverged++;
  console.error("FAIL     [guard] strict import allowlist did not reject unknown import");
} else {
  console.log("PASS     [guard] strict import allowlist explicitly rejects unknown imports");
}

const summary = {
  node_version: process.version,
  strict_import_guard_ok: strictImportGuardOk,
  allow_divergence_mode: allowDivergence,
  passed,
  diverged,
  total: manifest.cases.length,
  results: reportRows,
};
fs.writeFileSync(path.join(artDir, "results.json"), JSON.stringify(summary, null, 2) + "\n");
console.log(`\nSUMMARY: ${passed}/${manifest.cases.length} matched VM, ${diverged} diverged`);
if (diverged > 0 && !allowDivergence) {
  process.exit(1);
}
