import assert from "node:assert/strict";
import test from "node:test";
import { verify } from "./verdict.mjs";

const match = { name: "scalar", status: "MATCH" };
const skip = {
  name: "lifted_binary_float_abs_skip_control",
  status: "SKIPPED_WASMGEN",
  target_skip_reason: "run_case: bulk_eval @emit_inst(16); emit_all: bulk_eval @emit_inst(50)",
};
const check = (cases, guard = true) =>
  verify({ cases, strict_import_guard_ok: guard }, [match.name, skip.name], "MATCH");

test("accept the named control alongside exact parity", () => check([match, skip]));
test("reject a divergence, a different skip or a broken import guard", () => {
  assert.throws(() => check([{ ...match, status: "DIVERGED" }, skip]));
  assert.throws(() => check([{ ...skip, name: match.name }, skip]));
  assert.throws(() => check([match, { ...skip, target_skip_reason: "unknown" }]));
  assert.throws(() => check([match, skip], false));
});
test("reject incomplete and duplicate results", () => {
  assert.throws(() => check([match]));
  assert.throws(() => check([match, match]));
});
