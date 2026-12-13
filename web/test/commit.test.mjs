import test from "node:test";
import assert from "node:assert/strict";

import { COOLDOWN_MS, holdNeutral, holdState, holdUpdate, markCommitted } from "../src/commit.js";

/** Feed `key` (null = neutral) every 33ms from t0 for ms; return commit times. */
function run(g, key, t0, ms, holdMs = 330) {
  const commits = [];
  for (let t = t0; t < t0 + ms; t += 33) {
    if (key === null) {
      holdNeutral(g, t);
      continue;
    }
    if (holdUpdate(g, key, t, holdMs).commit) {
      markCommitted(g, key, t);
      commits.push(t);
    }
  }
  return commits;
}

test("a held sign commits once after holdMs and does not repeat", () => {
  const g = holdState();
  const commits = run(g, "A", 0, 3000);
  assert.equal(commits.length, 1);
  assert.ok(commits[0] >= 330 && commits[0] < 400);
});

test("a brief neutral pause re-arms the same letter (double letters)", () => {
  const g = holdState();
  assert.equal(run(g, "L", 0, 1000).length, 1);
  run(g, null, 1000, 200);
  assert.equal(run(g, "L", 1200, 1000).length, 1);
});

test("a flicker shorter than holdMs never commits", () => {
  const g = holdState();
  assert.equal(run(g, "B", 0, 200).length, 0);
  assert.equal(run(g, "C", 200, 200).length, 0);
});

test("motion signs skip the hold but respect the cooldown", () => {
  const g = holdState();
  assert.equal(holdUpdate(g, "J", 0, 330, { instant: true }).commit, true);
  markCommitted(g, "J", 0);
  assert.equal(holdUpdate(g, "Z", COOLDOWN_MS - 1, 330, { instant: true }).commit, false);
  assert.equal(holdUpdate(g, "Z", COOLDOWN_MS, 330, { instant: true }).commit, true);
});
