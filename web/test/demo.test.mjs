import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Recognizer } from "../src/recognizer.js";
import { GestureClassifier } from "../src/classifier.js";
import { WordProcessor } from "../src/words.js";
import { holdState, holdNeutral, holdUpdate, markCommitted } from "../src/commit.js";
import { DEMO_FPS, demoFrames } from "../src/demo.js";
import { DEMO_POSES, DEMO_SIZE, DEMO_TEXT } from "../src/demo-data.js";

const json = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

// The demo must actually work: replay it the way main.js does, with the
// shipped model and hold timer at the default settings. No autocorrect: every
// letter must be read right on its own.
for (const mode of ["letters", "all"]) {
  test(`demo types "${DEMO_TEXT}" in ${mode} mode`, () => {
    const recognizer = new Recognizer({
      classifier: new GestureClassifier(json("../public/model/gesture_mlp.json")),
      calibration: null,
      motion: null,
    });
    recognizer.setMode(mode);
    const words = new WordProcessor(null);
    const g = holdState();
    let now = 0;
    for (const hand of demoFrames(DEMO_TEXT, DEMO_POSES)) {
      now += 1000 / DEMO_FPS;
      const res = recognizer.recognize(hand, "Right", DEMO_SIZE.width, DEMO_SIZE.height, now);
      if (!res.label) {
        holdNeutral(g, now);
        if (words.onIdle(now)) g.lastCommitted = "";
        continue;
      }
      words.setPreview(res.label);
      if (holdUpdate(g, res.label, now, 330).commit) {
        words.addGesture(res.label, res.category);
        markCommitted(g, res.label, now);
      }
    }
    words.flush();
    assert.equal(words.transcript.trim().toLowerCase(), DEMO_TEXT.toLowerCase());
  });
}
