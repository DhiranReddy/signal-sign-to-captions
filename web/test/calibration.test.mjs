/**
 * Calibration: k-NN behaviour plus the dataset round-trip.
 *
 *   node --test "web/test/*.test.mjs"
 *
 * The module persists through localStorage, which Node has no notion of, so a
 * minimal in-memory stand-in is installed before importing it.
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

const { Calibration, SequenceRecorder, MIN_SAMPLES, MAX_SAMPLES } = await import(
  "../src/calibration.js"
);
const { landmarksToFeatures } = await import("../src/features.js");

// Samples are stored in pixel space, so features are built with width/height 1.
const featuresOf = (hand, handedness = "Right") =>
  landmarksToFeatures(hand, handedness, 1, 1);

/** A distinct but hand-shaped landmark set, seeded for repeatability. */
function hand(seed) {
  return Array.from({ length: 21 }, (_, i) => ({
    x: 300 + Math.sin(seed * 7.3 + i * 0.7) * 90,
    y: 300 + Math.cos(seed * 5.1 + i * 0.9) * 90,
    z: 0,
  }));
}

function jitter(h, amount, rng = Math.random) {
  return h.map((p) => ({
    x: p.x + (rng() - 0.5) * amount,
    y: p.y + (rng() - 0.5) * amount,
    z: p.z,
  }));
}

function fresh() {
  store.clear();
  return new Calibration();
}

test("no prediction before any samples exist", () => {
  const c = fresh();
  assert.equal(c.predict(featuresOf(hand(1))), null);
  assert.equal(c.isActive, false);
});

test("a label below MIN_SAMPLES is ignored", () => {
  const c = fresh();
  const a = hand(1);
  for (let i = 0; i < MIN_SAMPLES - 1; i += 1) c.add("A", jitter(a, 2));

  assert.equal(c.countFor("A"), MIN_SAMPLES - 1);
  assert.deepEqual(c.trainedLabels, []);
  assert.equal(c.predict(featuresOf(a)), null);
});

test("matches the label whose samples are nearest", () => {
  const c = fresh();
  const a = hand(1);
  const b = hand(9);
  for (let i = 0; i < 12; i += 1) {
    c.add("A", jitter(a, 2));
    c.add("B", jitter(b, 2));
  }

  assert.equal(c.predict(featuresOf(jitter(a, 3))).label, "A");
  assert.equal(c.predict(featuresOf(jitter(b, 3))).label, "B");
});

test("rejects a shape unlike anything recorded", () => {
  const c = fresh();
  const a = hand(1);
  for (let i = 0; i < 12; i += 1) c.add("A", jitter(a, 2));
  assert.equal(c.predict(featuresOf(hand(42))), null);
});

test("pruning does not change which label wins", () => {
  // The distance loop exits early once a row cannot beat the current worst
  // neighbour; that must never turn into a wrong (partial) distance.
  const c = fresh();
  const labels = ["A", "B", "C", "D"];
  labels.forEach((label, index) => {
    const centre = hand(index * 3 + 1);
    for (let i = 0; i < 10; i += 1) c.add(label, jitter(centre, 2));
  });

  for (const [index, label] of labels.entries()) {
    const probe = featuresOf(jitter(hand(index * 3 + 1), 3));
    assert.equal(c.predict(probe).label, label, `probe for ${label}`);
  }
});

test("samples per label are capped, keeping the newest", () => {
  const c = fresh();
  const a = hand(1);
  for (let i = 0; i < MAX_SAMPLES + 10; i += 1) c.add("A", jitter(a, 2));
  assert.equal(c.countFor("A"), MAX_SAMPLES);
});

test("samples survive a reload and clear() removes them", () => {
  const c = fresh();
  const a = hand(1);
  for (let i = 0; i < 12; i += 1) c.add("A", jitter(a, 2));

  const reloaded = new Calibration();
  assert.equal(reloaded.countFor("A"), 12);
  assert.equal(reloaded.predict(featuresOf(jitter(a, 3))).label, "A");

  reloaded.clear("A");
  assert.equal(new Calibration().countFor("A"), 0);
});

test("unreadable storage degrades to empty rather than throwing", () => {
  store.clear();
  store.set("signal.calibration.v2", "{not json");
  const c = new Calibration();
  assert.equal(c.total, 0);
  assert.equal(c.isActive, false);
});

/* ------------------------------------------------- dataset round-trip */

test("export produces the trainer's JSONL shape", () => {
  const c = fresh();
  for (let i = 0; i < 3; i += 1) c.add("NEED_HELP", jitter(hand(2), 2), "Left");

  const lines = c.toJSONL().trim().split("\n");
  assert.equal(lines.length, 3);

  const record = JSON.parse(lines[0]);
  assert.deepEqual(Object.keys(record).sort(), ["handedness", "label", "landmarks"]);
  assert.equal(record.label, "NEED_HELP");
  assert.equal(record.handedness, "Left");
  assert.equal(record.landmarks.length, 21);
  assert.equal(record.landmarks[0].length, 3);
  assert.ok(record.landmarks.every((p) => p.every(Number.isFinite)));
});

test("import restores samples that then match", () => {
  const source = fresh();
  const a = hand(1);
  for (let i = 0; i < 12; i += 1) source.add("A", jitter(a, 2));
  const exported = source.toJSONL();

  const target = fresh();
  assert.equal(target.fromJSONL(exported), 12);
  assert.equal(target.countFor("A"), 12);
  assert.equal(target.predict(featuresOf(jitter(a, 3))).label, "A");
});

test("import skips malformed lines instead of failing", () => {
  const c = fresh();
  const good = JSON.stringify({
    label: "A",
    handedness: "Right",
    landmarks: hand(1).map((p) => [p.x, p.y, p.z]),
  });
  const text = [
    good,
    "",
    "{not json",
    JSON.stringify({ label: "B", landmarks: [[0, 0, 0]] }), // wrong length
    JSON.stringify({ landmarks: hand(2).map((p) => [p.x, p.y, p.z]) }), // no label
    good,
  ].join("\n");

  assert.equal(c.fromJSONL(text), 2);
  assert.equal(c.countFor("A"), 2);
  assert.equal(c.countFor("B"), 0);
});

test("an empty calibration exports nothing", () => {
  assert.equal(fresh().toJSONL(), "");
});

test("multi-class calibration trains an in-browser softmax neural head", () => {
  const c = fresh();
  const one = hand(1);
  const two = hand(9);
  for (let i = 0; i < 8; i += 1) c.add("5", jitter(one, 2));
  assert.equal(c.mode, "knn");
  assert.equal(c.neuralAccuracy, null);

  for (let i = 0; i < 8; i += 1) c.add("YES", jitter(two, 2));
  assert.equal(c.mode, "softmax-nn");
  assert.ok(c.neuralAccuracy >= 0.9);

  const p1 = c.predict(featuresOf(jitter(one, 2)));
  assert.equal(p1.label, "5");
  assert.equal(p1.method, "softmax-nn");

  const p2 = c.predict(featuresOf(jitter(two, 2)));
  assert.equal(p2.label, "YES");
  assert.equal(p2.method, "softmax-nn");

  // Out-of-distribution shape still rejected
  assert.equal(c.predict(featuresOf(hand(42))), null);

  // Clearing back below 2 trained classes reverts to knn
  c.clear("YES");
  assert.equal(c.mode, "knn");
  assert.equal(c.neuralAccuracy, null);
});

test("custom phrase shortcuts create, persist, round-trip JSONL, and predict cleanly", () => {
  const c = fresh();
  const res1 = c.createCustomPhrase("Can you hear me?");
  assert.ok(res1);
  assert.equal(res1.created, true);
  assert.equal(res1.text, "Can you hear me?");
  assert.ok(res1.label.startsWith("CUSTOM_"));
  assert.equal(c.isCustom(res1.label), true);

  // Case-insensitive duplicate reuses the existing shortcut
  const dup = c.createCustomPhrase("  can you hear me? ");
  assert.equal(dup.created, false);
  assert.equal(dup.label, res1.label);

  const res2 = c.createCustomPhrase("Please mute");
  assert.equal(res2.created, true);

  const pose1 = hand(7);
  const pose2 = hand(13);
  for (let i = 0; i < 8; i += 1) {
    c.add(res1.label, jitter(pose1, 2));
    c.add(res2.label, jitter(pose2, 2));
  }

  assert.equal(c.predict(featuresOf(jitter(pose1, 2))).label, res1.label);
  assert.equal(c.predict(featuresOf(jitter(pose2, 2))).label, res2.label);
  assert.deepEqual(c.displayNames[res1.label], "Can you hear me?");

  // Survive reload from localStorage
  const reloaded = new Calibration();
  assert.equal(reloaded.isCustom(res1.label), true);
  assert.equal(reloaded.displayNames[res1.label], "Can you hear me?");
  assert.equal(reloaded.predict(featuresOf(jitter(pose1, 2))).label, res1.label);

  // JSONL export/import preserves custom display_text
  const exported = reloaded.toJSONL();
  assert.ok(exported.includes('"display_text":"Can you hear me?"'));

  const imported = fresh();
  imported.fromJSONL(exported);
  assert.equal(imported.isCustom(res1.label), true);
  assert.equal(imported.displayNames[res1.label], "Can you hear me?");
  assert.equal(imported.predict(featuresOf(jitter(pose2, 2))).label, res2.label);

  // Deleting custom phrase removes both samples and shortcut metadata
  assert.equal(imported.deleteCustomPhrase(res1.label), true);
  assert.equal(imported.isCustom(res1.label), false);
  assert.equal(imported.countFor(res1.label), 0);
});

test("SequenceRecorder records, persists, predicts custom motion trajectories, and exports JSONL", () => {
  store.clear();
  const sr = new SequenceRecorder();
  const clip = Array.from({ length: 8 }, (_, k) => ({
    t: 1000 + k * 70,
    ix: 440 + k * 14,
    iy: 300 - k * 10,
    px: 520 + k * 10,
    py: 330,
    wx: 480 + k * 10,
    wy: 460,
    palm: 100,
    states: ["curled", "extended", "curled", "curled", "curled"],
    twoHands: false,
    dx2: 0,
    dy2: 0,
    tipDist: 0,
  }));

  assert.equal(sr.addClip("CUSTOM_SWIPE", clip), true);
  assert.equal(sr.countFor("CUSTOM_SWIPE"), 1);

  const reloaded = new SequenceRecorder();
  const hit = reloaded.predict(clip);
  assert.ok(hit);
  assert.equal(hit.label, "CUSTOM_SWIPE");
  assert.ok(hit.confidence >= 0.95);

  // Stationary pose must be rejected
  const still = clip.map((f) => ({ ...f, ix: 440, iy: 300, px: 520, wx: 480 }));
  assert.equal(reloaded.predict(still), null);

  assert.match(reloaded.toJSONL(), /"type":"sequence"/);

  // Import sequence JSONL round-trips cleanly and skips malformed lines
  const imported = new SequenceRecorder();
  imported.clear();
  const payload = [
    reloaded.toJSONL().trim(),
    "{bad json",
    JSON.stringify({ label: "TOO_SHORT", type: "sequence", frames: [{ t: 0 }] }),
    JSON.stringify({ label: "A", landmarks: hand(1).map((p) => [p.x, p.y, p.z]) }),
  ].join("\n");
  assert.equal(imported.fromJSONL(payload), 1);
  assert.equal(imported.countFor("CUSTOM_SWIPE"), 1);
  assert.equal(imported.predict(clip)?.label, "CUSTOM_SWIPE");
});
