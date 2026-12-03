import test from "node:test";
import assert from "node:assert/strict";
import { MotionTracker } from "../src/motion.js";

const BASE = [
  [480, 460],
  [440, 435], [412, 405], [392, 378], [440, 430], // thumb folded
  [452, 372], [444, 330], [440, 358], [440, 384], // index curled
  [480, 364], [480, 318], [480, 348], [480, 374], // middle curled
  [508, 370], [514, 326], [518, 356], [521, 382], // ring curled
  [534, 384], [546, 350], [554, 328], [560, 308], // pinky extended
];

const toPts = (arr) => arr.map(([x, y]) => ({ x, y }));

function makeIndexPose() {
  const hand = BASE.map((p) => [...p]);
  // Extend index, curl pinky
  hand[6] = [444, 330];
  hand[7] = [440, 302];
  hand[8] = [437, 278];
  hand[19] = [554, 366];
  hand[20] = [560, 392];
  return hand;
}

function makeOpenPalm() {
  return [
    [480, 460],
    [440, 435], [412, 405], [392, 378], [376, 352],
    [452, 372], [444, 330], [440, 302], [437, 278],
    [480, 364], [480, 318], [480, 288], [480, 262],
    [508, 370], [514, 326], [518, 298], [521, 274],
    [534, 384], [546, 350], [554, 328], [560, 308],
  ];
}

test("stationary pinky-up hand does not trigger motion J", () => {
  const tracker = new MotionTracker();
  const hand = toPts(BASE);
  let res = null;
  for (let i = 0; i < 10; i += 1) {
    res = tracker.update(hand, "Left", 1000 + i * 40);
  }
  assert.equal(res, null);
});

test("pinky J curve triggers dynamic J recognition", () => {
  const tracker = new MotionTracker();
  // Whole hand keeps the pinky-up I-shape and traces a J curve (down, sideways, hook up)
  const offsets = [
    [0, 0],
    [0, 22],
    [0, 44],
    [-10, 58],
    [-28, 62],
    [-42, 50],
    [-50, 34],
  ];
  let hit = null;
  offsets.forEach(([dx, dy], i) => {
    const hand = BASE.map(([x, y]) => [x + dx, y + dy]);
    const r = tracker.update(toPts(hand), "Left", 1000 + i * 50);
    if (r) hit = r;
  });
  assert.ok(hit);
  assert.equal(hit.label, "J");
});

test("index Z zigzag triggers dynamic Z recognition", () => {
  const tracker = new MotionTracker();
  const baseIndex = makeIndexPose();
  const offsets = [
    [0, 0],
    [35, 0],
    [70, 2],
    [35, 25],
    [0, 48],
    [35, 50],
    [72, 52],
  ];
  let hit = null;
  offsets.forEach(([dx, dy], i) => {
    const hand = baseIndex.map(([x, y]) => [x + dx, y + dy]);
    const r = tracker.update(toPts(hand), "Left", 2000 + i * 50);
    if (r) hit = r;
  });
  assert.ok(hit);
  assert.equal(hit.label, "Z");
});

test("oscillating open palm triggers dynamic HELLO wave", () => {
  const tracker = new MotionTracker();
  const offsets = [0, 35, 70, 30, -10, 25, 65];
  let hit = null;
  offsets.forEach((dx, i) => {
    const hand = makeOpenPalm().map(([x, y]) => [x + dx, y]);
    const r = tracker.update(toPts(hand), "Left", 3000 + i * 50);
    if (r) hit = r;
  });
  assert.ok(hit);
  assert.equal(hit.label, "HELLO");
});
