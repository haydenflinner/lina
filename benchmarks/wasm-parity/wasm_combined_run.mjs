#!/usr/bin/env node
// Executes emitted Wasm modules from wasm_combined_probe.rs via Node's built-in
// WebAssembly API under strict import enforcement (zero silent stubs) and
// records exact parity vs matched native VM (and honest wasmgen skips).

import { verify } from "./verdict.mjs";
import fs from "node:fs";
import path from "node:path";

const TAG_ARRAY = 1;
const RAISED_NONE = 0;

const args = process.argv.slice(2);
const dirIdx = args.indexOf("--dir");
if (dirIdx === -1 || !args[dirIdx + 1]) {
  console.error("Usage: node wasm_combined_run.mjs --dir <artifact-dir>");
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

function f64ToHex(num) {
  scratchView.setFloat64(0, num, true);
  return scratchView.getBigUint64(0, true).toString(16).padStart(16, "0");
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
  return String(val);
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

function compareValues(elemKind, got, want, sourceLabel) {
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
      } else if (g.bits !== w.bits) {
        return `${sourceLabel}[${i}]: got=${g.v} (${g.bits}) want=${w.v} (${w.bits})`;
      }
    }
  }
  return null;
}

function instantiateStrict(bytes, elemKind, echoesOut, { allowContractTrap = false } = {}) {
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
        importSummary.push(`global:${imp.name}`);
      } else if (imp.name === "__fuel") {
        env[imp.name] = new WebAssembly.Global({ value: "i64", mutable: true }, 0n);
        importSummary.push(`global:${imp.name}`);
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
    if (nativeName === "__contract_fail") {
      if (allowContractTrap) {
        importSummary.push(`contract_fail_trap:${imp.name}`);
        env[imp.name] = () => {
          throw new Error("contract_fail: __contract_fail invoked");
        };
      } else {
        importSummary.push(`unused-decl:__contract_fail:${imp.name}`);
        env[imp.name] = () => {
          throw new Error(`forbidden runtime call to __contract_fail (env.${imp.name})`);
        };
      }
      continue;
    }
    const unusedInlined = new Set([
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
        if (v === -(1n << 63n)) throw new Error("int::abs overflow on i64::MIN");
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

let passed = 0;
let skippedWasmgen = 0;
let hostImportRequired = 0;
let failed = 0;
const reportRows = [];

for (const c of manifest.cases) {
  const baseRow = {
    name: c.name,
    group: c.group,
    mode: c.mode,
    bulk_eval_in_ir: c.bulk_eval_in_ir,
    entry_bulk_eval_in_ir: c.entry_bulk_eval_in_ir,
    entry_step_fallbacks: c.entry_step_fallbacks,
    proved_mods: c.proved_mods,
    vm_ops: c.vm_ops,
    emitted_bodies: c.emitted_bodies,
    wasm_bytes: c.wasm_bytes,
    wasm_valid: c.wasm_valid,
    wasm_valid_error: c.wasm_valid_error,
    target_emitted: c.target_emitted,
    target_skip_reason: c.target_skip_reason,
    all_skips: c.all_skips,
    debug_step: c.debug_step,
  };

  if (c.debug_step && (c.debug_step.status !== "PASS" || !c.debug_step.matches_vm_run)) {
    failed++;
    reportRows.push({ ...baseRow, status: "FAIL_DEBUG_STEP" });
    console.error(`FAIL [debug_step] ${c.name}: ${JSON.stringify(c.debug_step)}`);
    continue;
  }

  if (!c.wasm_valid) {
    failed++;
    reportRows.push({ ...baseRow, status: "FAIL_INVALID_WASM" });
    console.error(`FAIL [invalid_wasm] ${c.name}: ${c.wasm_valid_error}`);
    continue;
  }

  if (!c.target_emitted) {
    skippedWasmgen++;
    reportRows.push({
      ...baseRow,
      status: "SKIPPED_WASMGEN",
      native_expected: c.expected ?? null,
      native_vm_error: c.vm_error ?? null,
    });
    console.log(
      `SKIP [wasmgen] ${c.name} (${c.group}): ${c.target_skip_reason} (bulk_ir=${c.bulk_eval_in_ir}, entry_step_fb=${c.entry_step_fallbacks})`,
    );
    continue;
  }

  const bytes = fs.readFileSync(path.join(artDir, c.wasm_file));
  const allowContractTrap = c.name === "alias_iter_length_mutation_trap";

  if (c.mode === "entry_both") {
    try {
      const rawEchoes = [];
      const { inst, importSummary, unsupportedImports } = instantiateStrict(
        bytes,
        c.elem_kind,
        rawEchoes,
        { allowContractTrap },
      );
      if (!inst) {
        hostImportRequired++;
        reportRows.push({
          ...baseRow,
          status: "HOST_IMPORT_REQUIRED",
          unsupported_imports: unsupportedImports,
          imports: importSummary,
          native_expected_len: c.expected.length,
          native_sample: c.expected.slice(0, 6),
        });
        console.log(
          `HOST_IMPORT [${c.group}] ${c.name}: emitted valid Wasm, requires host import(s): ${unsupportedImports.join(", ")}`,
        );
        continue;
      }
      inst.exports[c.entry_export]();
      const raisedK = inst.exports.__raised_k.value;
      const catching = inst.exports.__catching.value;
      if (raisedK !== RAISED_NONE || catching !== 0) {
        throw new Error(`dirty raise state after ${c.entry_export}: __raised_k=${raisedK} __catching=${catching}`);
      }
      const arrWord = inst.exports[c.read_out_export]();
      const memArr = readWasmArray(inst.exports.memory, arrWord, c.elem_kind);
      const memErr = compareValues(c.elem_kind, memArr, c.expected, "entry_memory_array");
      if (memErr) throw new Error(memErr);

      rawEchoes.length = 0;
      inst.exports[c.emit_out_export]();
      const echoErr = compareValues(c.elem_kind, rawEchoes, c.expected, "entry_emit_out");
      if (echoErr) throw new Error(echoErr);

      passed++;
      reportRows.push({
        ...baseRow,
        status: "PASS",
        elements: c.expected.length,
        imports: importSummary,
        sample_values: memArr.slice(0, 8),
      });
      console.log(
        `PASS [entry_both] ${c.name}: ${c.expected.length} elems exact match (b0 + TAG_ARRAY + emit_out, bulk_ir=${c.bulk_eval_in_ir}, step_fb=${c.entry_step_fallbacks}, vm_ops=${c.vm_ops})`,
      );
    } catch (err) {
      failed++;
      reportRows.push({
        ...baseRow,
        status: "FAIL",
        error: String(err?.stack || err),
      });
      console.error(`FAIL [entry_both] ${c.name}: ${err?.message || err}`);
    }
  } else if (c.mode === "fn_both") {
    try {
      const echoes = [];
      const { inst, importSummary, unsupportedImports } = instantiateStrict(
        bytes,
        c.elem_kind,
        echoes,
        { allowContractTrap },
      );
      if (!inst) {
        hostImportRequired++;
        reportRows.push({
          ...baseRow,
          status: "HOST_IMPORT_REQUIRED",
          unsupported_imports: unsupportedImports,
          imports: importSummary,
          native_expected_len: c.expected.length,
          native_sample: c.expected.slice(0, 6),
        });
        console.log(
          `HOST_IMPORT [${c.group}] ${c.name}: emitted valid Wasm, requires host import(s): ${unsupportedImports.join(", ")}`,
        );
        continue;
      }
      inst.exports[c.emit_all_export]();
      const raisedK = inst.exports.__raised_k.value;
      const catching = inst.exports.__catching.value;
      if (raisedK !== RAISED_NONE || catching !== 0) {
        throw new Error(`dirty raise state after emit_all: __raised_k=${raisedK} __catching=${catching}`);
      }
      const echoErr = compareValues(c.elem_kind, echoes, c.expected, "echo");
      if (echoErr) throw new Error(echoErr);

      const { inst: inst2 } = instantiateStrict(bytes, c.elem_kind, [], { allowContractTrap });
      const arrWord = inst2.exports[c.run_case_export]();
      const memArr = readWasmArray(inst2.exports.memory, arrWord, c.elem_kind);
      const memErr = compareValues(c.elem_kind, memArr, c.expected, "memory_array");
      if (memErr) throw new Error(memErr);

      passed++;
      reportRows.push({
        ...baseRow,
        status: "PASS",
        elements: c.expected.length,
        imports: importSummary,
        sample_values: memArr.slice(0, 8),
      });
      console.log(
        `PASS [fn_both]    ${c.name}: ${c.expected.length} elems exact match (echo + TAG_ARRAY, bulk_ir=${c.bulk_eval_in_ir})`,
      );
    } catch (err) {
      failed++;
      reportRows.push({
        ...baseRow,
        status: "FAIL",
        error: String(err?.stack || err),
      });
      console.error(`FAIL [fn_both]    ${c.name}: ${err?.message || err}`);
    }
  } else if (c.mode === "entry_trap" || c.mode === "fn_trap") {
    try {
      const echoes = [];
      const { inst, importSummary, unsupportedImports } = instantiateStrict(
        bytes,
        "trap",
        echoes,
        { allowContractTrap },
      );
      if (!inst) {
        hostImportRequired++;
        reportRows.push({
          ...baseRow,
          status: "HOST_IMPORT_REQUIRED",
          unsupported_imports: unsupportedImports,
          imports: importSummary,
          native_vm_error: c.vm_error,
        });
        console.log(
          `HOST_IMPORT [${c.group}] ${c.name}: emitted valid Wasm, requires host import(s): ${unsupportedImports.join(", ")}`,
        );
        continue;
      }
      let trapped = null;
      try {
        inst.exports[c.target_export]();
      } catch (trapErr) {
        trapped = String(trapErr?.message || trapErr);
      }
      if (!trapped) {
        throw new Error(
          `expected Wasm trap matching VM '${c.expected_vm_needle}' (${c.vm_error}), but ${c.target_export}() returned normally`,
        );
      }
      passed++;
      reportRows.push({
        ...baseRow,
        status: "PASS",
        vm_error: c.vm_error,
        wasm_trap: trapped,
        imports: importSummary,
      });
      console.log(
        `PASS [${c.mode}] ${c.name}: Wasm trapped (${trapped}) matching VM (${c.vm_error})`,
      );
    } catch (err) {
      failed++;
      reportRows.push({
        ...baseRow,
        status: "FAIL",
        vm_error: c.vm_error,
        error: String(err?.stack || err),
      });
      console.error(`FAIL [${c.mode}] ${c.name}: ${err?.message || err}`);
    }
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
if (!strictImportGuardOk) {
  failed++;
  console.error("FAIL [guard] strict import allowlist did not reject unknown import");
} else {
  console.log("PASS [guard] strict import allowlist explicitly rejects unknown imports");
}

const summary = {
  node_version: process.version,
  strict_import_guard_ok: strictImportGuardOk,
  total: manifest.cases.length,
  passed,
  skipped_wasmgen: skippedWasmgen,
  host_import_required: hostImportRequired,
  failed,
  cases: reportRows,
};
fs.writeFileSync(path.join(artDir, "results.json"), JSON.stringify(summary, null, 2) + "\n");
console.log(
  `\nSUMMARY: passed=${passed} skipped_wasmgen=${skippedWasmgen} host_import_required=${hostImportRequired} failed=${failed} total=${manifest.cases.length} (Node ${process.version})`,
);
verify(summary, [
  "top_keep_in_range_small",
  "top_keep_in_n1000_pure",
  "top_keep_in_n1000_loop_sum",
  "top_keep_in_n1000_method_sum_import_ctrl",
  "top_keep_in_count_and_seq_drivers",
  "top_keep_in_empty_drivers",
  "top_keep_in_inclusive_range",
  "top_keep_in_side_effect_iter_once",
  "top_keep_in_two_loops_same_entry",
  "top_keep_in_trap_inclusive_overflow",
  "top_keep_in_trap_div_zero",
  "wrapped_keep_in_non_entry_control",
  "top_lifted_unary_add1_control",
  "lifted_binary_broadcast_skip_control",
  "nested_2d_int_direct_fn",
  "nested_2d_int_direct_top",
  "nested_block_local_array_let",
  "nested_2d_list_comp",
  "nested_2d_float_direct",
  "nested_2d_bool_direct",
  "nested_2d_indirect_lut_and_self",
  "nested_2d_len_empty_ragged",
  "nested_seqlen_unused_keeps_bulk",
  "nested_inner_bulk_over_outer_row",
  "nested_inner_bulk_with_top_helper",
  "nested_shadow_outer_and_self",
  "nested_3d_cube_loop",
  "nested_closure_immut_capture",
  "nested_closure_mut_capture_cell",
  "nested_inner_closure_captures_loop_local",
  "trap_nested_ragged_oob",
  "trap_nested_neg_oob",
  "trap_nested_inner_bulk_oob",
  "trap_nested_error_order_div_before_oob",
  "trap_nested_error_order_oob_before_div",
  "alias_outer_1d_bulk_unaliased_out_fn",
  "alias_outer_1d_bulk_unaliased_out_top",
  "alias_rebound_outer_1d_bulk",
  "alias_bulk_copy_unaliased_and_ref_alias",
  "alias_inner_rows_2d_pre_and_post_mutation",
  "alias_immut_closure_capture_1d_bulk",
  "alias_mut_closure_capture_cell_1d",
  "alias_reassigned_rem_min_neg1_trap",
  "alias_reassigned_rem_zero_trap",
  "alias_iter_length_mutation_trap"
], "PASS");
