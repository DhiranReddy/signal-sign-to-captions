import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { SequenceClassifier } from "../src/sequence.js";

const SPEC = JSON.parse(
  readFileSync(new URL("../public/model/sequence_mlp.json", import.meta.url), "utf8"),
);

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

test("trained SequenceClassifier rejects stationary poses", () => {
  const seq = new SequenceClassifier(SPEC);
  assert.equal(seq.ready, true);
  const hand = toPts(BASE);
  for (let i = 0; i < 10; i += 1) {
    assert.equal(seq.update(hand, "Left", 1000 + i * 50), null);
  }
});

test("trained SequenceClassifier predicts J from neural weights", () => {
  const seq = new SequenceClassifier(SPEC);
  const offsets = [
    [0, 0], [0, 22], [0, 44], [-10, 58], [-28, 62], [-42, 50], [-50, 34],
  ];
  let hit = null;
  offsets.forEach(([dx, dy], i) => {
    const hand = BASE.map(([x, y]) => [x + dx, y + dy]);
    const r = seq.update(toPts(hand), "Left", 1000 + i * 60);
    if (r) hit = r;
  });
  assert.ok(hit);
  assert.equal(hit.label, "J");
  assert.equal(hit.source, "sequence-nn");
  assert.ok(hit.confidence >= 0.78);
});

test("trained SequenceClassifier predicts Z from neural weights", () => {
  const seq = new SequenceClassifier(SPEC);
  const baseIndex = makeIndexPose();
  const offsets = [
    [0, 0], [35, 0], [70, 2], [35, 25], [0, 48], [35, 50], [72, 52],
  ];
  let hit = null;
  offsets.forEach(([dx, dy], i) => {
    const hand = baseIndex.map(([x, y]) => [x + dx, y + dy]);
    const r = seq.update(toPts(hand), "Left", 2000 + i * 60);
    if (r) hit = r;
  });
  assert.ok(hit);
  assert.equal(hit.label, "Z");
  assert.equal(hit.source, "sequence-nn");
});

test("trained SequenceClassifier predicts HELLO from wave motion", () => {
  const seq = new SequenceClassifier(SPEC);
  const offsets = [0, 35, 70, 30, -10, 25, 65];
  let hit = null;
  offsets.forEach((dx, i) => {
    const hand = makeOpenPalm().map(([x, y]) => [x + dx, y]);
    const r = seq.update(toPts(hand), "Left", 3000 + i * 60);
    if (r) hit = r;
  });
  assert.ok(hit);
  assert.equal(hit.label, "HELLO");
  assert.equal(hit.source, "sequence-nn");
});

test("trained SequenceClassifier rejects stationary two-hand poses", () => {
  const seq = new SequenceClassifier(SPEC);
  const primary = toPts(makeOpenPalm());
  const secondary = toPts(makeOpenPalm().map(([x, y]) => [x + 190, y + 40]));
  for (let i = 0; i < 10; i += 1) {
    assert.equal(seq.update(primary, "Left", 4000 + i * 50, secondary), null);
  }
});

test("trained SequenceClassifier predicts 2-hand STOP", () => {
  const seq = new SequenceClassifier(SPEC);
  let hit = null;
  for (let i = 0; i < 8; i += 1) {
    const u = i / 7;
    const dyDrop = u * 110;
    const primary = toPts(makeOpenPalm().map(([x, y]) => [x, y + dyDrop]));
    const secondary = toPts(makeOpenPalm().map(([x, y]) => [x, y + 135]));
    const r = seq.update(primary, "Left", 6000 + i * 60, secondary);
    if (r) hit = r;
  }
  assert.ok(hit);
  assert.equal(hit.label, "STOP");
  assert.equal(hit.source, "sequence-nn");
  assert.equal(hit.twoHands, true);
});

test("trained SequenceClassifier predicts 2-hand MORE", () => {
  const seq = new SequenceClassifier(SPEC);
  const curled = BASE.map((p) => [...p]);
  curled[19] = [554, 366];
  curled[20] = [560, 392];
  let hit = null;
  for (let i = 0; i < 8; i += 1) {
    const u = i / 7;
    const halfSep = 110 * (1 - u * 0.85);
    const primary = toPts(curled.map(([x, y]) => [x - halfSep, y]));
    const secondary = toPts(curled.map(([x, y]) => [x + halfSep, y]));
    const r = seq.update(primary, "Left", 8000 + i * 60, secondary);
    if (r) hit = r;
  }
  assert.ok(hit);
  assert.equal(hit.label, "MORE");
  assert.equal(hit.source, "sequence-nn");
  assert.equal(hit.twoHands, true);
});

test("trained SequenceClassifier predicts vertical GOODBYE wave", () => {
  const seq = new SequenceClassifier(SPEC);
  let hit = null;
  for (let i = 0; i < 10; i += 1) {
    const u = i / 9;
    const dy = Math.sin(u * Math.PI * 3.0) * 65;
    const hand = toPts(makeOpenPalm().map(([x, y]) => [x, y + dy]));
    const r = seq.update(hand, "Left", 10000 + i * 55);
    if (r) hit = r;
  }
  assert.ok(hit);
  assert.equal(hit.label, "GOODBYE");
  assert.equal(hit.source, "sequence-nn");
});
