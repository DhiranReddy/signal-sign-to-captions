/**
 * Digits 0-9 by their ASL handshapes. Each pose is a clean synthetic hand:
 * there is no photo dataset of digits, so these pin the rules, not accuracy.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { classifyNumber } from "../src/rules.js";
import { Recognizer } from "../src/recognizer.js";

const OPEN = [[480,460],[440,435],[412,405],[392,378],[376,352],[452,372],[444,330],[440,302],[437,278],[480,364],[480,318],[480,288],[480,262],[508,370],[514,326],[518,298],[521,274],[534,384],[546,350],[554,328],[560,308]];
const F = { i: [5, 6, 7, 8], m: [9, 10, 11, 12], r: [13, 14, 15, 16], p: [17, 18, 19, 20] };
const spread = (h) => h.map(([x, y], k) => [480 + (x - 480) * (k >= 5 ? 1.25 : 1), y]);
const curl = (h, fs) => {
  const o = h.map((p) => [...p]);
  for (const f of fs) {
    const [, pip, dip, tip] = F[f];
    o[tip] = [o[pip][0], o[pip][1] + 26];
    o[dip] = [o[pip][0], o[pip][1] + 14];
  }
  return o;
};
const tuck = (h) => { const o = h.map((p) => [...p]); o[3] = [470, 395]; o[4] = [492, 380]; return o; };
/** Thumb meets one fingertip; the other three stay up. */
const pinch = (f) => {
  const o = spread(OPEN);
  const [mcp, pip, dip, tip] = F[f];
  const meet = [(o[mcp][0] + 430) / 2, o[mcp][1] - 10];
  o[pip] = [o[mcp][0] - 4, o[mcp][1] - 26];
  o[dip] = [meet[0] + 8, meet[1] - 12];
  o[tip] = meet;
  o[3] = [meet[0] - 22, meet[1] + 18];
  o[4] = [meet[0] - 3, meet[1] + 2];
  return o;
};
const ZERO = (() => {
  const o = OPEN.map((p) => [...p]);
  for (const k of [4, 8, 12, 16, 20]) o[k] = [470 + (k % 5) * 4, 320];
  for (const k of [7, 11, 15, 19]) o[k] = [480, 300];
  return o;
})();

export const DIGIT_POSES = {
  0: ZERO,
  1: tuck(curl(OPEN, ["m", "r", "p"])),
  2: tuck(spread(curl(OPEN, ["r", "p"]))),
  3: spread(curl(OPEN, ["r", "p"])),
  4: tuck(spread(OPEN)),
  5: spread(OPEN),
  6: pinch("p"),
  7: pinch("r"),
  8: pinch("m"),
  9: pinch("i"),
};

const px = (h) => h.map(([x, y]) => ({ x, y }));

test("each digit's ASL handshape is read as that digit", () => {
  for (const [digit, pose] of Object.entries(DIGIT_POSES)) {
    assert.equal(classifyNumber(px(pose), "Right"), digit, `digit ${digit}`);
  }
});

test("Numbers mode returns every digit, even the ones shaped like O, V, B and F", () => {
  // A model that is confident about a letter must not block Numbers mode.
  const classifier = {
    labels: ["O", "V", "B", "F"],
    predict: () => ({ label: "V", confidence: 0.99 }),
    setMode() {},
    reset() {},
  };
  const r = new Recognizer({ classifier, calibration: null, motion: null });
  r.setMode("numbers");
  for (const [digit, pose] of Object.entries(DIGIT_POSES)) {
    const hand = pose.map(([x, y]) => ({ x: x / 960, y: y / 540, z: 0 }));
    assert.equal(r.recognizeFrame(hand, "Right", 960, 540).label, digit, `digit ${digit}`);
  }
});
