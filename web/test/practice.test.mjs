import test from "node:test";
import assert from "node:assert/strict";

const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
  clear: () => store.clear(),
};

const { coachFeedback, PracticeSession } = await import("../src/practice.js");

const OPEN_PALM = [
  { x: 480, y: 460 },
  { x: 440, y: 435 }, { x: 412, y: 405 }, { x: 392, y: 378 }, { x: 376, y: 352 },
  { x: 452, y: 372 }, { x: 444, y: 330 }, { x: 440, y: 302 }, { x: 437, y: 278 },
  { x: 480, y: 364 }, { x: 480, y: 318 }, { x: 480, y: 288 }, { x: 480, y: 262 },
  { x: 508, y: 370 }, { x: 514, y: 326 }, { x: 518, y: 298 }, { x: 521, y: 274 },
  { x: 534, y: 384 }, { x: 546, y: 350 }, { x: 554, y: 328 }, { x: 560, y: 308 },
];

const clone = (h) => h.map((p) => ({ ...p }));

function fold(h, fingers) {
  const out = clone(h);
  const map = {
    thumb: [4, 2],
    index: [8, 6],
    middle: [12, 10],
    ring: [16, 14],
    pinky: [20, 18],
  };
  for (const name of fingers) {
    if (name === "thumb") {
      out[4] = { x: 438, y: 430 };
    } else {
      const [tip, pip] = map[name];
      out[tip] = { x: out[pip].x, y: out[pip].y + 26 };
    }
  }
  return out;
}

test("coachFeedback gives specific finger curl/extend cues", () => {
  // Open palm shown when target is I -> should suggest curling index, middle & ring
  const res = coachFeedback("I", OPEN_PALM, "Left");
  assert.equal(res.aligned, false);
  assert.ok(res.tips.some((t) => t.includes("Curl") && t.includes("index") && t.includes("ring")));

  // Fist shown when target is L -> should prompt extending index & thumb
  const fist = fold(OPEN_PALM, ["thumb", "index", "middle", "ring", "pinky"]);
  const resL = coachFeedback("L", fist, "Left");
  assert.equal(resL.aligned, false);
  assert.ok(resL.tips.some((t) => t.includes("Extend index")));
  assert.ok(resL.tips.some((t) => t.includes("Extend thumb")));
});

test("coachFeedback detects spread vs together and aligned handshapes", () => {
  // Valid V shape should align cleanly
  const vPose = fold(OPEN_PALM, ["thumb", "ring", "pinky"]);
  vPose[8] = { x: 418, y: 278 };
  vPose[12] = { x: 505, y: 262 };
  const okV = coachFeedback("V", vPose, "Left");
  assert.equal(okV.aligned, true);

  // Same hand tested against U should tell user to bring index & middle together
  const mismatchU = coachFeedback("U", vPose, "Left");
  assert.equal(mismatchU.aligned, false);
  assert.ok(mismatchU.tips.some((t) => t.includes("together")));
});

test("PracticeSession tracks streaks, skips, weakest signs, and persistence", () => {
  store.clear();
  const s = new PracticeSession();
  s.setDeck("alphabet", 1000);
  assert.equal(s.currentTarget, "A");

  s.recordHit(1500);
  assert.equal(s.streak, 1);
  assert.equal(s.accuracyPct, 100);

  s.advance(2000);
  assert.equal(s.currentTarget, "B");
  s.skip(2500); // skips B -> streak resets, moves to C
  assert.equal(s.streak, 0);
  assert.equal(s.currentTarget, "C");
  assert.equal(s.accuracyPct, 50);

  s.skip(3000); // skips C
  s.skip(3500); // skips D
  const weak = s.weakestLabels(3);
  assert.ok(weak.includes("B"));

  // Reloading preserves recorded stats
  const reloaded = new PracticeSession();
  assert.equal(reloaded.stats.B.attempts, 1);
  assert.equal(reloaded.stats.A.hits, 1);
});
