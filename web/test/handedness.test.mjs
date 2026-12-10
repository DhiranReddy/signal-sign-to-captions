/**
 * Detector handedness is flipped to the legacy convention the models, rules
 * and stored samples use; stored v2 calibration samples are migrated once.
 */

import test from "node:test";
import assert from "node:assert/strict";

const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
  clear: () => store.clear(),
};

const { fromTasksHandedness } = await import("../src/features.js");
const { Calibration } = await import("../src/calibration.js");

test("Tasks handedness is flipped; missing labels use the fallback", () => {
  assert.equal(fromTasksHandedness("Left", "Right"), "Right");
  assert.equal(fromTasksHandedness("Right", "Right"), "Left");
  assert.equal(fromTasksHandedness(undefined, "Right"), "Right");
  assert.equal(fromTasksHandedness(undefined, "Left"), "Left");
});

test("v2 calibration samples get their handedness flipped once, then move to v3", () => {
  const lm = Array.from({ length: 21 }, (_, i) => [300 + i * 3, 300 - i * 5, 0]);
  store.set("signal.calibration.v2", JSON.stringify({ A: [{ lm, h: "Left" }, { lm, h: "Right" }] }));

  const cal = new Calibration();
  assert.deepEqual(cal.samples.get("A").map((r) => r.h), ["Right", "Left"]);
  assert.equal(store.has("signal.calibration.v2"), false);

  // Loading again reads v3 as-is: no second flip.
  const again = new Calibration();
  assert.deepEqual(again.samples.get("A").map((r) => r.h), ["Right", "Left"]);
});
