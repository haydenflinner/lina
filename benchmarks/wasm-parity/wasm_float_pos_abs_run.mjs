#!/usr/bin/env node
// Executes emitted Wasm modules from wasm_float_pos_abs_probe.rs under strict
// import enforcement and compares exact IEEE-754 64-bit hex bits (including
// `-0.0` sign bit `8000000000000000` vs `+0.0` `0000000000000000`) against
// matched native VM output, recording divergences and skips honestly.

import { verify } from "./verdict.mjs";
import fs from "node:fs";
import path from "node:path";

const TAG_ARRAY = 1;
const RAISED_NONE = 0;

const args = process.argv.slice(2);
const dirIdx = args.indexOf("--dir");
if (dirIdx === -1 || !args[dirIdx + 1]) {
  console.error("Usage: node wasm_float_pos_abs_run.mjs --dir <artifact-dir>");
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

function f64ToInfo(num) {
  scratchView.setFloat64(0, num, true);
  const bits = scratchView.getBigUint64(0, true).toString(16).padStart(16, "0");
  let kind = "finite";
  if (Number.isNaN(num)) kind = "NaN";
  else if (!Number.isFinite(num)) kind = num > 0 ? "Infinity" : "-Infinity";
  else if (Object.is(num, -0)) kind = "-0.0";
  const repr = Object.is(num, -0) ? "-0.0" : String(num);
  return { repr, kind, bits };
}

function decodeEcho(val, paramCode, elemKind) {
  if (elemKind === "int") {
    if (paramCode === "i" || paramCode === "w") {
      return BigInt.asIntN(64, val).toString();
    }
    throw new Error(`int echo unexpected paramCode '${paramCode}'`);
  }
  if (paramCode === "f") return f64ToInfo(val);
  if (paramCode === "w" || paramCode === "i") return f64ToInfo(bitsToF64(val));
  throw new Error(`float echo unexpected paramCode '${paramCode}'`);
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
  if (len > cap) throw new Error(`corrupt array header: len=${len} > cap=${cap}`);
  const out = [];
  for (let i = 0; i < len; i++) {
    const off = dataPtr + i * 8;
    if (elemKind === "int") {
      out.push(dv.getBigInt64(off, true).toString());
    } else {
      out.push(f64ToInfo(dv.getFloat64(off, true)));
    }
  }
  return out;
}

function diffArrays(elemKind, got, want) {
  const diffs = [];
  if (got.length !== want.length) {
    diffs.push(`length got=${got.length} want=${want.length}`);
    return diffs;
  }
  for (let i = 0; i < want.length; i++) {
    if (elemKind === "int") {
      if (got[i] !== want[i]) {
        diffs.push(`[${i}] wasm=${got[i]} vm=${want[i]}`);
      }
    } else {
      if (got[i].bits !== want[i].bits) {
        diffs.push(
          `[${i}] wasm=${got[i].repr}(0x${got[i].bits}) vs vm=${want[i].repr}(0x${want[i].bits})`,
        );
      }
    }
  }
  return diffs;
}

function instantiateStrict(bytes, elemKind, echoesOut) {
  const mod = new WebAssembly.Module(bytes);
  const env = {};
  const importSummary = [];
  const unsupportedImports = [];
  for (const imp of WebAssembly.Module.imports(mod)) {
    if (imp.module !== "env") {
      unsupportedImports.push(`${imp.module}.${imp.name}`);
      continue;
    }
    if (imp.kind === "global") {
      if (imp.name === "__pause") {
        env[imp.name] = new WebAssembly.Global({ value: "i32", mutable: true }, 0);
        importSummary.push("global:__pause");
      } else if (imp.name === "__fuel") {
        env[imp.name] = new WebAssembly.Global({ value: "i64", mutable: true }, 0n);
        importSummary.push("global:__fuel");
      } else {
        unsupportedImports.push(`global:env.${imp.name}`);
      }
      continue;
    }
    if (imp.kind !== "function") {
      unsupportedImports.push(`${imp.kind}:env.${imp.name}`);
      continue;
    }
    const m = /^n(\d+)_([ifbw]*)_([ifbwv])$/.exec(imp.name);
    if (!m) {
      unsupportedImports.push(`env.${imp.name}`);
      continue;
    }
    const nid = Number(m[1]);
    const paramCodes = m[2];
    const retCode = m[3];
    const nativeName = manifest.native_names[String(nid)];
    if (!nativeName) {
      unsupportedImports.push(`unknown_nid:${nid}:env.${imp.name}`);
      continue;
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
    const unusedInlined = new Set([
      "__contract_fail",
      "float::abs",
      "float::min",
      "float::max",
      "float::floor",
      "float::clamp",
      "float::to",
      "float::to_int",
    ]);
    if (unusedInlined.has(nativeName)) {
      importSummary.push(`unused-decl:${nativeName}:${imp.name}`);
      env[imp.name] = () => {
        throw new Error(`forbidden runtime call to ${nativeName} (env.${imp.name})`);
      };
      continue;
    }
    if (nativeName === "int::abs") {
      importSummary.push(`int::abs:${imp.name}`);
      env[imp.name] = (x) => {
        const v = BigInt.asIntN(64, x);
        if (v === -(1n << 63n)) throw new Error("int::abs overflow");
        return v < 0n ? -v : v;
      };
      continue;
    }
    unsupportedImports.push(`${nativeName}:env.${imp.name}`);
  }
  if (unsupportedImports.length > 0) {
    return { inst: null, importSummary, unsupportedImports };
  }
  const inst = new WebAssembly.Instance(mod, { env });
  return { inst, importSummary, unsupportedImports: [] };
}

let matched = 0;
let diverged = 0;
let skippedWasmgen = 0;
let compileErrors = 0;
let hostImportRequired = 0;
let runtimeErrors = 0;
const rows = [];

for (const c of manifest.cases) {
  if (c.compile_error) {
    compileErrors++;
    rows.push({ ...c, status: "COMPILE_ERROR" });
    console.log(`COMPILE_ERR  ${c.name}: ${c.compile_error.slice(0, 100)}`);
    continue;
  }
  if (!c.wasm_valid) {
    runtimeErrors++;
    rows.push({ ...c, status: "INVALID_WASM" });
    console.error(`INVALID_WASM ${c.name}: ${c.wasm_valid_error}`);
    continue;
  }
  if (!c.target_emitted) {
    skippedWasmgen++;
    rows.push({ ...c, status: "SKIPPED_WASMGEN" });
    console.log(
      `SKIP_WASMGEN ${c.name}: ${c.target_skip_reason} | vm=${JSON.stringify(c.vm_expected)}`,
    );
    continue;
  }

  const bytes = fs.readFileSync(path.join(artDir, c.wasm_file));
  const echoes = [];
  const { inst, importSummary, unsupportedImports } = instantiateStrict(
    bytes,
    c.elem_kind,
    echoes,
  );
  if (!inst) {
    hostImportRequired++;
    rows.push({
      ...c,
      status: "HOST_IMPORT_REQUIRED",
      imports: importSummary,
      unsupported_imports: unsupportedImports,
    });
    console.log(`HOST_IMPORT  ${c.name}: ${unsupportedImports.join(", ")}`);
    continue;
  }

  try {
    inst.exports[c.emit_all_export]();
    const raisedK = inst.exports.__raised_k.value;
    const catching = inst.exports.__catching.value;
    if (raisedK !== RAISED_NONE || catching !== 0) {
      throw new Error(`dirty raise state: __raised_k=${raisedK} __catching=${catching}`);
    }
    const { inst: inst2 } = instantiateStrict(bytes, c.elem_kind, []);
    const arrWord = inst2.exports[c.run_case_export]();
    const memArr = readWasmArray(inst2.exports.memory, arrWord, c.elem_kind);

    const echoVsMem = diffArrays(c.elem_kind, echoes, memArr);
    if (echoVsMem.length > 0) {
      throw new Error(`echo vs memory mismatch: ${echoVsMem.join("; ")}`);
    }
    const diffs = diffArrays(c.elem_kind, memArr, c.vm_expected);
    if (diffs.length === 0) {
      matched++;
      rows.push({
        ...c,
        status: "MATCH",
        imports: importSummary,
        wasm_actual: memArr,
        diffs: [],
      });
      console.log(
        `MATCH        ${c.name.padEnd(42)} | focus=${c.focus_body} pre_upos=${c.ir_pre.unary_positive} post_upos=${c.ir_post_expand.unary_positive} wasm_f64_abs=${c.wasm_inspect.f64_abs}`,
      );
    } else {
      diverged++;
      rows.push({
        ...c,
        status: "DIVERGED",
        imports: importSummary,
        wasm_actual: memArr,
        diffs,
      });
      console.log(
        `DIVERGED     ${c.name.padEnd(42)} | focus=${c.focus_body} pre_upos=${c.ir_pre.unary_positive} post_upos=${c.ir_post_expand.unary_positive} wasm_f64_abs=${c.wasm_inspect.f64_abs} | ${diffs.join(" ; ")}`,
      );
    }
  } catch (err) {
    runtimeErrors++;
    rows.push({ ...c, status: "RUNTIME_ERROR", error: String(err?.stack || err) });
    console.error(`RUNTIME_ERR  ${c.name}: ${err?.message || err}`);
  }
}

const bogus = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x7e, 0x01, 0x7e,
  0x02, 0x13, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x0b,
  0x6e, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x5f, 0x69, 0x5f, 0x69, 0x00, 0x00,
]);
const guardRes = instantiateStrict(bogus, "int", []);
const strictImportGuardOk =
  guardRes.inst === null &&
  guardRes.unsupportedImports.some((s) => s.includes("unknown_nid:999999"));
console.log(
  strictImportGuardOk
    ? "PASS [guard] strict import allowlist explicitly rejects unknown imports"
    : "FAIL [guard] strict import allowlist did not reject unknown import",
);

const summary = {
  node_version: process.version,
  strict_import_guard_ok: strictImportGuardOk,
  total: manifest.cases.length,
  matched,
  diverged,
  skipped_wasmgen: skippedWasmgen,
  host_import_required: hostImportRequired,
  compile_errors: compileErrors,
  runtime_errors: runtimeErrors,
  cases: rows,
};
fs.writeFileSync(path.join(artDir, "results.json"), JSON.stringify(summary, null, 2) + "\n");
console.log(
  `\nSUMMARY: matched=${matched} diverged=${diverged} skipped_wasmgen=${skippedWasmgen} host_import_required=${hostImportRequired} compile_errors=${compileErrors} runtime_errors=${runtimeErrors} total=${manifest.cases.length} (Node ${process.version})`,
);
verify(summary, [
  "scalar_float_pos_fn_neg_and_neg_zero",
  "scalar_float_loop_push_pos_array",
  "bulk_float_collect_pos_array",
  "lifted_fn_pos_f_neg_float_array",
  "scalar_float_runtime_neg_zero_pos_vs_abs",
  "scalar_float_pos_vs_abs_infinity",
  "scalar_float_abs_fn_neg_and_neg_zero",
  "bulk_float_array_abs_neg_and_neg_zero",
  "lifted_fn_abs_f_neg_float_array",
  "lifted_binary_float_abs_skip_control",
  "bulk_float_array_neg_and_neg_zero",
  "const_float_pos_neg_and_neg_zero",
  "direction_suffix_neg_float_up",
  "lifted_array_unary_pos_float",
  "int_pos_and_abs_scalar_and_bulk_control"
], "MATCH");
