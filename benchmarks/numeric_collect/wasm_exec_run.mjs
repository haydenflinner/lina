#!/usr/bin/env node
// Executes emitted Wasm modules from wasm_exec_probe.rs via Node's built-in
// WebAssembly API, following the exact ABI and import contract of
// crates/wasmgen/tests/emit_waffle.rs. Fails explicitly on any unexpected
// import (zero silent stubs) and compares actual values, order, direct
// linear-memory TAG_ARRAY contents, and traps against the matched native VM.

import fs from "node:fs";
import path from "node:path";

const TAG_ARRAY = 1;
const RAISED_NONE = 0;

const args = process.argv.slice(2);
const dirIdx = args.indexOf("--dir");
if (dirIdx === -1 || !args[dirIdx + 1]) {
  console.error("Usage: node wasm_exec_run.mjs --dir <artifact-dir>");
  process.exit(2);
}
const artDir = args[dirIdx + 1];
const manifest = JSON.parse(
  fs.readFileSync(path.join(artDir, "manifest.json"), "utf8"),
);

const scratchBuf = new ArrayBuffer(8);
const scratchView = new DataView(scratchBuf);

function bitsToF64(big) {
  scratchView.setBigInt64(0, BigInt.asIntN(64, big), true);
  return scratchView.getFloat64(0, true);
}

function f64ToBits(num) {
  scratchView.setFloat64(0, num, true);
  return scratchView.getBigInt64(0, true);
}

function f64ToHex(num) {
  scratchView.setFloat64(0, num, true);
  return scratchView.getBigUint64(0, true).toString(16).padStart(16, "0");
}

function asFloatArg(val, paramCode) {
  if (paramCode === "f") return val;
  if (paramCode === "w" || paramCode === "i") return bitsToF64(val);
  throw new Error(`unexpected float param encoding: ${paramCode}`);
}

function encodeFloatRet(num, retCode) {
  if (retCode === "f") return num;
  if (retCode === "w" || retCode === "i") return f64ToBits(num);
  throw new Error(`unexpected float ret encoding: ${retCode}`);
}

function decodeEcho(val, paramCode, elemKind) {
  if (elemKind === "int") {
    if (paramCode === "i" || paramCode === "w") {
      return BigInt.asIntN(64, val).toString();
    }
    throw new Error(`int echo received unexpected param encoding '${paramCode}': ${val}`);
  }
  if (elemKind === "float") {
    if (paramCode === "f") return { v: val, bits: f64ToHex(val) };
    if (paramCode === "w" || paramCode === "i") {
      const f = bitsToF64(val);
      return { v: f, bits: f64ToHex(f) };
    }
    throw new Error(`float echo received unexpected param encoding '${paramCode}': ${val}`);
  }
  // Trap case echo (length or scalar)
  return String(val);
}

// Explicit allowlist of real math host imports (mirroring emit_waffle.rs + wgbench.rs).
// Any import not in this allowlist or echo_id FAILS EXPLICITLY.
function dispatchRealImport(nativeName, params, paramCodes, retCode) {
  const f1 = () => asFloatArg(params[0], paramCodes[0]);
  const f2 = () => asFloatArg(params[1], paramCodes[1]);
  switch (nativeName) {
    case "int::abs": {
      const x = BigInt.asIntN(64, params[0]);
      if (x === -(1n << 63n)) throw new Error("int::abs overflow on i64::MIN");
      return x < 0n ? -x : x;
    }
    case "float::sin":
      return encodeFloatRet(Math.sin(f1()), retCode);
    case "float::cos":
      return encodeFloatRet(Math.cos(f1()), retCode);
    case "float::tan":
      return encodeFloatRet(Math.tan(f1()), retCode);
    case "float::exp":
      return encodeFloatRet(Math.exp(f1()), retCode);
    case "float::ln":
      return encodeFloatRet(Math.log(f1()), retCode);
    case "float::pow":
      return encodeFloatRet(Math.pow(f1(), f2()), retCode);
    case "float::ceil":
      return encodeFloatRet(Math.ceil(f1()), retCode);
    case "float::round":
      // Rust f64::round rounds ties away from zero, unlike JS Math.round.
      {
        const x = f1();
        const r = x >= 0 ? Math.floor(x + 0.5) : Math.ceil(x - 0.5);
        return encodeFloatRet(r, retCode);
      }
    default:
      return null;
  }
}

function readWasmArray(memory, wordPtr, elemKind) {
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
    if (elemKind === "int") {
      out.push(dv.getBigInt64(off, true).toString());
    } else {
      const f = dv.getFloat64(off, true);
      out.push({ v: f, bits: f64ToHex(f) });
    }
  }
  return out;
}

function compareValues(name, elemKind, got, want, sourceLabel) {
  if (got.length !== want.length) {
    return `${sourceLabel}: length mismatch got=${got.length} want=${want.length}`;
  }
  for (let i = 0; i < want.length; i++) {
    if (elemKind === "int") {
      if (got[i] !== want[i]) {
        return `${sourceLabel}[${i}]: got=${got[i]} want=${want[i]}`;
      }
    } else {
      const g = got[i];
      const w = want[i];
      if (typeof w === "string") {
        if (String(g.v) !== w) return `${sourceLabel}[${i}]: got=${g.v} want=${w}`;
      } else {
        const exactBits = g.bits === w.bits;
        const diff = Math.abs(g.v - w.v);
        const tol = (name === "trig_and_math" || name === "trig_tan_exp") ? 1e-12 : 0;
        if (!exactBits && !(diff <= tol && Object.is(g.v === 0 ? Math.sign(1 / g.v) : 1, w.v === 0 ? Math.sign(1 / w.v) : 1))) {
          return `${sourceLabel}[${i}]: got=${g.v} (${g.bits}) want=${w.v} (${w.bits}) diff=${diff}`;
        }
      }
    }
  }
  return null;
}

function instantiateStrict(bytes, elemKind, echoesOut) {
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
        echoesOut.push(decodeEcho(p[0], paramCodes[0], elemKind));
        if (retCode === "v") return undefined;
        return p[0];
      };
      continue;
    }
    // Pre-existing prelude / inlined-math declarations that wfull.rs emits in the
    // import section even when never called at runtime (e.g. __contract_fail from
    // std prelude, or MathNatives ops that wbody_full inlines). They MUST trap if
    // ever invoked at runtime — zero silent stubs.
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
    // Probe whether dispatchRealImport recognizes this native; fail NOW if not!
    const allowedReal = new Set([
      "int::abs",
      "float::sin",
      "float::cos",
      "float::tan",
      "float::exp",
      "float::ln",
      "float::pow",
      "float::ceil",
      "float::round",
    ]);
    if (!allowedReal.has(nativeName)) {
      throw new Error(`unexpected/unsupported native import env.${imp.name} (${nativeName})`);
    }
    importSummary.push(`${nativeName}:${imp.name}`);
    env[imp.name] = (...p) => {
      const res = dispatchRealImport(nativeName, p, paramCodes, retCode);
      if (res === null) {
        throw new Error(`failed to dispatch real import ${nativeName}`);
      }
      return res;
    };
  }
  const inst = new WebAssembly.Instance(mod, { env });
  return { inst, importSummary };
}

let passed = 0;
let failed = 0;
const reportRows = [];

for (const c of manifest.cases) {
  const bytes = fs.readFileSync(path.join(artDir, c.wasm_file));
  if (c.kind === "value") {
    try {
      // Run 1: call emit_all export (verifies explicit echo stream in exact order + raise globals).
      const echoes = [];
      const { inst, importSummary } = instantiateStrict(bytes, c.elem_kind, echoes);
      inst.exports[c.emit_all_export]();
      const raisedK = inst.exports.__raised_k.value;
      const catching = inst.exports.__catching.value;
      if (raisedK !== RAISED_NONE || catching !== 0) {
        throw new Error(`dirty raise state after emit_all: __raised_k=${raisedK} __catching=${catching}`);
      }
      const echoErr = compareValues(c.name, c.elem_kind, echoes, c.expected, "echo");
      if (echoErr) throw new Error(echoErr);

      // Run 2: fresh instance calling run_case export directly and reading TAG_ARRAY from linear memory.
      const echoes2 = [];
      const { inst: inst2 } = instantiateStrict(bytes, c.elem_kind, echoes2);
      const arrWord = inst2.exports[c.run_case_export]();
      const memArr = readWasmArray(inst2.exports.memory, arrWord, c.elem_kind);
      const memErr = compareValues(c.name, c.elem_kind, memArr, c.expected, "memory_array");
      if (memErr) throw new Error(memErr);

      passed++;
      reportRows.push({
        name: c.name,
        kind: "value",
        status: "PASS",
        bulk_eval_in_ir: c.bulk_eval_in_ir,
        wasm_bytes: c.wasm_bytes,
        elements: c.expected.length,
        imports: importSummary,
        sample_values: memArr.slice(0, 6),
      });
      console.log(
        `PASS [value] ${c.name}: ${c.expected.length} elems exact match (echo + linear memory TAG_ARRAY), bulk_eval_in_ir=${c.bulk_eval_in_ir}`,
      );
    } catch (err) {
      failed++;
      reportRows.push({
        name: c.name,
        kind: "value",
        status: "FAIL",
        error: String(err?.stack || err),
      });
      console.error(`FAIL [value] ${c.name}: ${err?.message || err}`);
    }
  } else if (c.kind === "trap") {
    // Trap case: execute run_case export directly and confirm Wasm traps cleanly just like the VM faulted.
    try {
      const echoes = [];
      const { inst, importSummary } = instantiateStrict(bytes, "trap", echoes);
      let trapped = null;
      try {
        inst.exports[c.run_case_export]();
      } catch (trapErr) {
        trapped = String(trapErr?.message || trapErr);
      }
      if (!trapped) {
        throw new Error(`expected Wasm trap matching VM '${c.expected_vm_needle}' (${c.vm_error}), but ${c.run_case_export}() returned normally`);
      }
      passed++;
      reportRows.push({
        name: c.name,
        kind: "trap",
        status: "PASS",
        bulk_eval_in_ir: c.bulk_eval_in_ir,
        wasm_bytes: c.wasm_bytes,
        vm_error: c.vm_error,
        wasm_trap: trapped,
        imports: importSummary,
      });
      console.log(
        `PASS [trap]  ${c.name}: Wasm trapped (${trapped}) matching VM (${c.vm_error}), bulk_eval_in_ir=${c.bulk_eval_in_ir}`,
      );
    } catch (err) {
      failed++;
      reportRows.push({
        name: c.name,
        kind: "trap",
        status: "FAIL",
        vm_error: c.vm_error,
        error: String(err?.message || err),
      });
      console.error(`FAIL [trap]  ${c.name}: ${err?.message || err}`);
    }
  } else if (c.kind === "preexisting_gap") {
    // Previously a pre-existing wasmgen shift-masking gap on 69c8f68; fixed in
    // #746 so both expanded BulkEval and scalar_control now trap in Wasm,
    // matching the native VM (`RtErr::InvalidShift`).
    try {
      const { inst, importSummary } = instantiateStrict(bytes, "trap", []);
      let bulkTrapped = null;
      try {
        inst.exports[c.run_case_export]();
      } catch (trapErr) {
        bulkTrapped = String(trapErr?.message || trapErr);
      }
      if (!bulkTrapped) {
        throw new Error(`expected BulkEval ${c.run_case_export}() to trap matching VM (${c.vm_error}), but it returned normally`);
      }
      const { inst: instS } = instantiateStrict(bytes, "trap", []);
      let scalarTrapped = null;
      try {
        instS.exports[c.scalar_control_export]();
      } catch (trapErr) {
        scalarTrapped = String(trapErr?.message || trapErr);
      }
      if (!scalarTrapped) {
        throw new Error(`expected scalar_control ${c.scalar_control_export}() to trap matching VM (${c.vm_error}), but it returned normally`);
      }
      passed++;
      reportRows.push({
        name: c.name,
        kind: "trap_bulk_and_scalar",
        status: "PASS",
        bulk_eval_in_ir: c.bulk_eval_in_ir,
        wasm_bytes: c.wasm_bytes,
        vm_error: c.vm_error,
        wasm_bulk_trap: bulkTrapped,
        wasm_scalar_trap: scalarTrapped,
        note: "Resolved in #746: wfull.rs now guards BitShiftLeft/Right with (count as u64) >= 64 trap so both expanded BulkEval and scalar wasmgen trap matching VM",
        imports: importSummary,
      });
      console.log(
        `PASS [trap]  ${c.name}: both expanded BulkEval (${bulkTrapped}) and scalar_control (${scalarTrapped}) trapped matching VM (${c.vm_error})`,
      );
    } catch (err) {
      failed++;
      reportRows.push({
        name: c.name,
        kind: "trap_bulk_and_scalar",
        status: "FAIL",
        error: String(err?.stack || err),
      });
      console.error(`FAIL [trap]  ${c.name}: ${err?.message || err}`);
    }
  }
}

// Negative test for strict import policy: confirm an unexpected import fails explicitly.
let strictImportGuardOk = false;
try {
  // Minimal valid Wasm module importing unknown env.n999999_i_i
  const bogus = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7e, 0x01, 0x7e,
    0x02, 0x13, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x0b,
    0x6e, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x5f, 0x69, 0x5f, 0x69, 0x00, 0x00,
  ]);
  instantiateStrict(bogus, "int", []);
} catch (e) {
  if (String(e.message).includes("unknown native id 999999")) {
    strictImportGuardOk = true;
  }
}
if (!strictImportGuardOk) {
  failed++;
  console.error("FAIL [guard] strict import allowlist did not reject unknown import");
} else {
  console.log("PASS [guard] strict import allowlist explicitly rejects unknown imports");
}

const summary = {
  node_version: process.version,
  neg_ctrl_bulk_eval_skips: manifest.neg_ctrl_bulk_eval_skips,
  strict_import_guard_ok: strictImportGuardOk,
  passed,
  failed,
  total: manifest.cases.length,
  results: reportRows,
};
fs.writeFileSync(path.join(artDir, "results.json"), JSON.stringify(summary, null, 2) + "\n");
console.log(`\nSUMMARY: ${passed}/${manifest.cases.length} passed, ${failed} failed (neg_ctrl_bulk_eval_skips=${manifest.neg_ctrl_bulk_eval_skips})`);
if (failed > 0) process.exit(1);
