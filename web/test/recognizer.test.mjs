/**
 * Fusion policy: which source wins, and when the bundled model is allowed in.
 *
 *   node --test "web/test/*.test.mjs"
 *
 * Rule correctness itself is covered by tools/check_rules_parity.py, which
 * compares the JS rules against the Python originals over 600 hands.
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

const { Recognizer } = await import("../src/recognizer.js");
const { Calibration } = await import("../src/calibration.js");
const { landmarksToFeatures } = await import("../src/features.js");

const W = 960;
const H = 540;

// A neutral open hand in pixel space; fingers rise from a wrist at the bottom.
const OPEN = [
  [480, 460], [440, 435], [412, 405], [392, 378], [376, 352],
  [452, 372], [444, 330], [440, 302], [437, 278],
  [480, 364], [480, 318], [480, 288], [480, 262],
  [508, 370], [514, 326], [518, 298], [521, 274],
  [534, 384], [546, 350], [554, 328], [560, 308],
];

const norm = (hand) => hand.map(([x, y]) => ({ x: x / W, y: y / H, z: 0 }));

/** Pull the given fingertips back toward their PIP joint. */
function curl(hand, pairs) {
  const out = hand.map((p) => [...p]);
  for (const [tip, pip] of pairs) {
    out[tip] = [out[pip][0], out[pip][1] + 26];
  }
  return out;
}

const ALL_FINGERS = [[4, 2], [8, 6], [12, 10], [16, 14], [20, 18]];
const FIST = curl(OPEN, ALL_FINGERS);
const INDEX_UP = curl(OPEN, [[4, 2], [12, 10], [16, 14], [20, 18]]);
const PEACE = curl(OPEN, [[4, 2], [16, 14], [20, 18]]);

function make({ calibration = null, classifier = null } = {}) {
  return new Recognizer({ classifier, calibration });
}

test("rules recognise distinct shapes as distinct labels", () => {
  const r = make();
  const seen = new Map();
  for (const [name, hand] of [
    ["open", OPEN], ["fist", FIST], ["index", INDEX_UP], ["peace", PEACE],
  ]) {
    r.reset();
    const result = r.recognizeFrame(norm(hand), "Right", W, H);
    assert.ok(result.label, `${name} should be recognised`);
    assert.equal(result.source, "rules");
    seen.set(name, result.label);
  }
  // The failure this replaced was every shape collapsing to one label.
  assert.equal(new Set(seen.values()).size, seen.size, `distinct: ${[...seen]}`);
});

test("a confident model outranks the rules for letters", () => {
  const classifier = {
    predict: () => ({ label: "Q", confidence: 0.95 }),
    setMode() {},
    reset() {},
  };
  const hand = norm(PEACE);

  const byRule = make().recognizeFrame(hand, "Right", W, H);
  assert.equal(byRule.source, "rules");
  assert.notEqual(byRule.label, "Q");

  const withModel = make({ classifier });
  const result = withModel.recognizeFrame(hand, "Right", W, H);
  assert.equal(result.label, "Q");
  assert.equal(result.source, "model");
});

test("turning the model off falls back to the rules", () => {
  const calls = [];
  const classifier = {
    predict: (...args) => {
      calls.push(args);
      return { label: "Q", confidence: 0.95 };
    },
    setMode() {},
    reset() {},
  };
  const r = make({ classifier });
  r.useModel = false;

  const result = r.recognizeFrame(norm(PEACE), "Right", W, H);
  assert.equal(result.source, "rules");
  assert.equal(calls.length, 0, "a disabled model must not be consulted");
});

test("an unconfident model is not overridden by a rule letter", () => {
  // Rule letters are 27% accurate on held-out photos; the model's doubt wins.
  const classifier = {
    predict: () => ({ label: "Q", confidence: 0.55 }),
    setMode() {},
    reset() {},
  };
  const result = make({ classifier }).recognizeFrame(norm(PEACE), "Right", W, H);
  assert.equal(result.label, null);
});

test("digits and phrases still come from the rules", () => {
  // The model's vocabulary is A-Z only, so it can never answer these.
  const classifier = {
    predict: () => ({ label: null, confidence: 0 }),
    setMode() {},
    reset() {},
  };
  const r = make({ classifier });
  r.setMode("words");
  const result = r.recognizeFrame(norm(OPEN), "Right", W, H);
  if (result.label) {
    assert.equal(result.source, "rules");
    assert.ok(result.label.length > 1);
  }
});

test("your own samples outrank the rules", () => {
  store.clear();
  const calibration = new Calibration();
  const hand = norm(PEACE);

  // Teach the peace shape as something else entirely. Calibration stores
  // pixel-space landmarks, which is what the recorder captures.
  const pixels = PEACE.map(([x, y]) => ({ x, y, z: 0 }));
  for (let i = 0; i < 12; i += 1) calibration.add("THANK_YOU", pixels, "Right");

  const bare = make();
  const byRule = bare.recognizeFrame(hand, "Right", W, H);
  assert.equal(byRule.source, "rules");
  assert.notEqual(byRule.label, "THANK_YOU");

  const classifier = {
    predict: () => ({ label: "Q", confidence: 0.99 }),
    setMode() {},
    reset() {},
  };
  const tuned = make({ calibration, classifier });
  const mine = tuned.recognizeFrame(hand, "Right", W, H);
  assert.equal(mine.label, "THANK_YOU", "your samples outrank even a sure model");
  assert.equal(mine.source, "you");
});

test("a taught sample that is only nearby does not override a confident model", () => {
  store.clear();
  const calibration = new Calibration();
  const pixels = PEACE.map(([x, y]) => ({ x, y, z: 0 }));
  for (let i = 0; i < 12; i += 1) calibration.add("THANK_YOU", pixels, "Right");

  // Peace with both raised fingers half bent: close enough to match the
  // taught shape (distance ~0.86), but not a copy of it.
  const bent = PEACE.map((p) => [...p]);
  bent[8] = [bent[8][0] + 15, bent[8][1] + 30];
  bent[12] = [bent[12][0], bent[12][1] + 30];
  const hand = norm(bent);
  const near = calibration.predict(landmarksToFeatures(hand, "Right", W, H));
  assert.ok(near && near.distance >= 0.5, `expected a loose match, got ${near?.distance}`);

  const sure = { predict: () => ({ label: "D", confidence: 0.95 }), setMode() {}, reset() {} };
  assert.equal(make({ calibration, classifier: sure }).recognizeFrame(hand, "Right", W, H).label, "D");

  const unsure = { predict: () => ({ label: null, confidence: 0.4 }), setMode() {}, reset() {} };
  const mine = make({ calibration, classifier: unsure }).recognizeFrame(hand, "Right", W, H);
  assert.equal(mine.label, "THANK_YOU", "with the model unsure, your sample still answers");
  assert.equal(mine.source, "you");
  // A confident "between signs" (NO_SIGN) also vetoes a loose match.
  const between = { predict: () => ({ label: null, confidence: 0.9, rejected: true }), setMode() {}, reset() {} };
  const moving = make({ calibration, classifier: between }).recognizeFrame(hand, "Right", W, H);
  assert.notEqual(moving.label, "THANK_YOU");
});

test("mode filters which labels may be returned", () => {
  const r = make();
  const hand = norm(INDEX_UP);

  r.setMode("all");
  const all = r.recognizeFrame(hand, "Right", W, H);
  assert.ok(all.label);

  // Index-up resolves to a digit/letter, so Words mode must reject it.
  r.setMode("words");
  const words = r.recognizeFrame(hand, "Right", W, H);
  assert.ok(words.label === null || words.label.length > 1);

  r.setMode("letters");
  const letters = r.recognizeFrame(hand, "Right", W, H);
  assert.ok(letters.label === null || letters.label.length === 1);
});

test("category matches the label kind", () => {
  const r = make();
  const result = r.recognizeFrame(norm(PEACE), "Right", W, H);
  const expected = /^[0-9]$/.test(result.label)
    ? "number"
    : result.label.length === 1
      ? "letter"
      : "phrase";
  assert.equal(result.category, expected);
});

test("no hand clears the smoothing window", () => {
  const r = make();
  for (let i = 0; i < 4; i += 1) r.recognize(norm(PEACE), "Right", W, H);
  assert.ok(r.history.length > 0);

  const empty = r.recognize(null, "Right", W, H);
  assert.equal(empty.label, null);
  assert.equal(r.history.length, 0);
});

test("smoothing holds a steady reading across frames", () => {
  const r = make();
  let last = null;
  for (let i = 0; i < 6; i += 1) {
    last = r.recognize(norm(PEACE), "Right", W, H);
  }
  assert.ok(last.label);
  assert.ok(last.confidence > 0);
});

test("in mixed mode a confident letter beats a lookalike phrase rule; Words mode keeps the phrase", () => {
  // Static phrase rules fired on a third of held-out letter photos; letting
  // them outrank a confident model made ALL mode 38% wrong.
  const classifier = {
    predict: () => ({ label: "B", confidence: 0.96, runnerUp: { label: "U", confidence: 0.02 } }),
    setMode() {},
    reset() {},
  };
  const r = make({ classifier });
  r.setMode("all");
  const allResult = r.recognizeFrame(norm(OPEN), "Left", W, H);
  assert.equal(allResult.label, "B");
  assert.equal(allResult.source, "model");

  r.setMode("words");
  const wordsResult = r.recognizeFrame(norm(OPEN), "Left", W, H);
  assert.equal(wordsResult.label, "HELLO");
  assert.equal(wordsResult.source, "rules");
});

test("when the model rejects the hand (NO_SIGN), phrases still come from the rules", () => {
  // The real model calls an open palm NO_SIGN, so HELLO stays reachable in ALL mode.
  const classifier = {
    predict: () => ({ label: null, confidence: 0.9 }),
    setMode() {},
    reset() {},
  };
  const r = make({ classifier });
  r.setMode("all");
  const result = r.recognizeFrame(norm(OPEN), "Left", W, H);
  assert.equal(result.label, "HELLO");
  assert.equal(result.source, "rules");
});

test("when the trained MLP includes phrase labels, neural inference takes priority over rules", () => {
  const classifier = {
    labels: ["A", "B", "HELLO"],
    predict: () => ({ label: "HELLO", confidence: 0.91, runnerUp: null }),
    setMode() {},
    reset() {},
  };
  const r = make({ classifier });
  r.setMode("all");
  const result = r.recognizeFrame(norm(OPEN), "Left", W, H);
  assert.equal(result.label, "HELLO");
  assert.equal(result.source, "model");
});
