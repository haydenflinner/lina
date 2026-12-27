import assert from "node:assert/strict";

// Pin each exception to its source case and reason. A different skip, a
// missing case or a new backend divergence must break the parity check.
const exceptions = new Map([
  ["lifted_binary_broadcast_skip_control", "SKIPPED_WASMGEN"],
  ["lifted_binary_float_abs_skip_control", "SKIPPED_WASMGEN"],
  ["top_keep_in_n1000_method_sum_import_ctrl", "HOST_IMPORT_REQUIRED"],
  ["lifted_array_unary_pos_float", "COMPILE_ERROR"],
]);

export function verify(summary, expectedNames, success) {
  assert.equal(summary.strict_import_guard_ok, true, "import control failed");
  const pending = new Set(expectedNames);
  assert.equal(pending.size, expectedNames.length, "duplicate expected name");
  for (const row of summary.cases) {
    assert.ok(pending.delete(row.name), "unexpected or duplicate case " + row.name);
    const expected = exceptions.get(row.name) ?? success;
    assert.equal(row.status, expected, row.name + " returned " + row.status);
    if (expected === "SKIPPED_WASMGEN") {
      assert.match(row.target_skip_reason, /run_case: bulk_eval .*emit_all: bulk_eval /);
    } else if (expected === "HOST_IMPORT_REQUIRED") {
      assert.equal(row.unsupported_imports.length, 1);
      assert.match(row.unsupported_imports[0], /^\[int\]::sum:env\.n\d+_w_i$/);
    } else if (expected === "COMPILE_ERROR") {
      assert.match(row.compile_error, /cannot use .\+. with type .\[float\]./);
    }
  }
  assert.deepEqual([...pending], [], "missing cases: " + [...pending].join(", "));
}
