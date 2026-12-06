import test from "node:test";
import assert from "node:assert/strict";
import {
  CMD_BACK,
  CMD_CLEAR,
  CMD_SPACE,
  CMD_SPEAK,
  detectStudioCommand,
  isCommandGatePalm,
} from "../src/commands.js";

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
    thumb: [4, 2, 438, 430],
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

test("gate ignores single hand and dual open palms (keeps 2-hand STOP clear)", () => {
  assert.equal(isCommandGatePalm(OPEN_PALM, "Left"), true);
  assert.deepEqual(detectStudioCommand(OPEN_PALM, "Left", null, "Right"), {
    armed: false,
    command: null,
    meta: null,
  });
  assert.deepEqual(detectStudioCommand(OPEN_PALM, "Left", clone(OPEN_PALM), "Right"), {
    armed: false,
    command: null,
    meta: null,
  });
});

test("detects all four hands-free studio commands cleanly", () => {
  const gate = clone(OPEN_PALM);
  const fist = fold(OPEN_PALM, ["thumb", "index", "middle", "ring", "pinky"]);
  const one = fold(OPEN_PALM, ["thumb", "middle", "ring", "pinky"]);
  const thumbsUp = fold(OPEN_PALM, ["index", "middle", "ring", "pinky"]);
  const shaka = fold(OPEN_PALM, ["index", "middle", "ring"]);

  assert.equal(detectStudioCommand(fist, "Left", gate, "Right").command, CMD_BACK);
  assert.equal(detectStudioCommand(one, "Left", gate, "Right").command, CMD_SPACE);
  assert.equal(detectStudioCommand(thumbsUp, "Left", gate, "Right").command, CMD_SPEAK);
  assert.equal(detectStudioCommand(shaka, "Left", gate, "Right").command, CMD_CLEAR);
});

test("works symmetrically regardless of which hand is the open-palm modifier", () => {
  const gate = clone(OPEN_PALM);
  const fist = fold(OPEN_PALM, ["thumb", "index", "middle", "ring", "pinky"]);

  assert.equal(detectStudioCommand(gate, "Right", fist, "Left").command, CMD_BACK);
  assert.equal(detectStudioCommand(fist, "Left", gate, "Right").command, CMD_BACK);
});

test("ignores non-command dual curled hands (keeps 2-hand MORE clear)", () => {
  const fistA = fold(OPEN_PALM, ["thumb", "index", "middle", "ring", "pinky"]);
  const fistB = fold(OPEN_PALM, ["thumb", "index", "middle", "ring", "pinky"]);
  assert.deepEqual(detectStudioCommand(fistA, "Left", fistB, "Right"), {
    armed: false,
    command: null,
    meta: null,
  });
});
