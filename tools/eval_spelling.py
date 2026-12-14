#!/usr/bin/env python3
"""
What actually gets typed when someone fingerspells words.

eval_pipeline.py scores single frames. This replays whole words through the
shipped browser code, frame by frame at 30 fps: the recognizer with its
smoothing window, the hold-to-commit logic (web/src/commit.js) and the word
processor with autocorrect (web/src/words.js). Each letter is a held-out
photo held for --sign-ms with per-frame tracking jitter, letters are joined by
a --move-ms blend, and the hand drops between words.

    python tools/eval_spelling.py
    python tools/eval_spelling.py --hold-ms 250 330 450 --sign-ms 400 600

Limits: poses come from still photos of different people, transitions are
linear blends, and words with J or Z (motion signs) or double letters (signed
with a bounce) are left out, so treat this as a relative measure for tuning,
not a promise.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.constants import MIDDLE_MCP, WRIST  # noqa: E402
from src.custom_dataset import DatasetError, load_landmarks  # noqa: E402
from src.model_io import load_model  # noqa: E402

WEB = ROOT / "web"

DRIVER = """
import { Recognizer } from "%(web)s/src/recognizer.js";
import { GestureClassifier } from "%(web)s/src/classifier.js";
import { SpellCorrector, WordProcessor } from "%(web)s/src/words.js";
import { holdState, holdNeutral, holdUpdate, markCommitted } from "%(web)s/src/commit.js";
import { readFileSync } from "node:fs";

const { poses, words, configs, seed } = JSON.parse(readFileSync(process.argv[2], "utf8"));
const classifier = new GestureClassifier(JSON.parse(readFileSync("%(web)s/public/model/gesture_mlp.json", "utf8")));
const corrector = new SpellCorrector(JSON.parse(readFileSync("%(web)s/public/model/words.json", "utf8")));
const FRAME = 1000 / 30;

function rng(a) {  // mulberry32
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r) { return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); }

const results = [];
for (const cfg of configs) {
  const r = rng(seed);
  const recognizer = new Recognizer({ classifier, calibration: null, motion: null });
  recognizer.setMode(cfg.mode);
  const out = { raw: [], corrected: [] };
  for (const useCorrector of [false, true]) {
    const r2 = rng(seed);
    const typist = new WordProcessor(useCorrector ? corrector : null);
    const g = holdState();
    let t = 0;
    const frame = (lm) => {
      t += FRAME;
      const hand = lm && lm.map(([x, y]) => ({ x: x + gauss(r2) * cfg.jitter, y: y + gauss(r2) * cfg.jitter, z: 0 }));
      const res = recognizer.recognize(hand, "Right", 1, 1, t);
      if (!res.label) {
        holdNeutral(g, t);
        if (typist.onIdle(t)) g.lastCommitted = "";
        return;
      }
      typist.setPreview(res.label);
      if (holdUpdate(g, res.label, t, cfg.holdMs).commit) {
        const text = res.category === "phrase" ? res.label.toLowerCase().replace(/_/g, " ") : res.label;
        typist.addGesture(text, res.category);
        markCommitted(g, res.label, t);
      }
    };
    const pick = (letter) => {
      const options = poses[letter];
      return options[Math.floor(r2() * options.length)];
    };
    for (const word of words) {
      let prev = null;
      for (const letter of word.toUpperCase()) {
        const pose = pick(letter);
        if (prev) {
          const steps = Math.max(1, Math.round(cfg.moveMs / FRAME));
          for (let s = 1; s <= steps; s += 1) {
            const a = s / (steps + 1);
            frame(prev.map((p, i) => [p[0] * (1 - a) + pose[i][0] * a, p[1] * (1 - a) + pose[i][1] * a]));
          }
        }
        for (let s = 0; s < Math.round(cfg.signMs / FRAME); s += 1) frame(pose);
        prev = pose;
      }
      for (let s = 0; s < Math.round(1200 / FRAME); s += 1) frame(null);  // hand down
      typist.flush();
      (useCorrector ? out.corrected : out.raw).push(typist.transcript.trim().split(/\\s+/).pop() || "");
      typist.clear();
      recognizer.reset();
    }
  }
  results.push({ ...cfg, ...out });
}
console.log(JSON.stringify(results));
"""


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def normalised_right_hands(L: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Wrist at a fixed spot, palm 100 px, every hand as a right hand."""
    xy = L[:, :, :2] - L[:, WRIST : WRIST + 1, :2]
    xy[H == "Left", :, 0] *= -1  # mirrored + "Right" gives the same features
    palm = np.linalg.norm(xy[:, MIDDLE_MCP], axis=1)[:, None, None]
    return xy / np.maximum(palm, 1e-6) * 100 + np.array([320.0, 400.0])


def pick_words(count: int, rng: np.random.Generator) -> list[str]:
    ranked = json.loads((WEB / "public" / "model" / "words.json").read_text(encoding="utf-8"))
    ok = [
        w for w in ranked[:5000]
        if 3 <= len(w) <= 8 and w.isalpha() and w.isascii()
        and not set(w) & {"j", "z"} and all(a != b for a, b in zip(w, w[1:]))
    ]
    return [str(w) for w in rng.choice(ok, size=min(count, len(ok)), replace=False)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--words", type=int, default=150)
    parser.add_argument("--hold-ms", type=int, nargs="+", default=[330], help="app hold-to-commit time(s)")
    parser.add_argument("--sign-ms", type=int, nargs="+", default=[600], help="how long the signer holds each letter")
    parser.add_argument("--move-ms", type=int, default=200, help="transition between letters")
    parser.add_argument("--jitter", type=float, default=1.5, help="per-frame tracking noise, px at palm = 100 px")
    parser.add_argument("--mode", nargs="+", default=["letters", "all"])
    args = parser.parse_args()

    if shutil.which("node") is None:
        print("node not found — install Node.js.")
        return 2
    _, meta = load_model(ROOT / "models" / "gesture_mlp.json")
    try:
        L, H, y, _, _ = load_landmarks()
    except DatasetError as exc:
        print(f"skipped: {exc}")
        return 0
    test = np.array(meta.get("split", {}).get("test_indices", []), dtype=int)
    if not len(test) or test.max() >= len(y):
        print("skipped: dataset does not match the model's persisted split")
        return 0

    P = normalised_right_hands(L[test], H[test])
    poses = {str(c): P[y[test] == c].round(2).tolist() for c in np.unique(y[test])}
    words = pick_words(args.words, np.random.default_rng(3))
    configs = [
        {"mode": m, "holdMs": h, "signMs": s, "moveMs": args.move_ms, "jitter": args.jitter}
        for m in args.mode for h in args.hold_ms for s in args.sign_ms
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "in.json").write_text(json.dumps({"poses": poses, "words": words, "configs": configs, "seed": 11}))
        (tmp / "driver.mjs").write_text(DRIVER % {"web": WEB.as_posix()}, encoding="utf-8")
        proc = subprocess.run(["node", str(tmp / "driver.mjs"), str(tmp / "in.json")], capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr)
        return 1

    letters = sum(len(w) for w in words)
    print(f"{len(words)} words, {letters} letters, {args.move_ms} ms blend between letters\n")
    print(f"{'mode':<8} {'hold':>5} {'sign':>5}   {'CER raw':>8} {'words raw':>10}   {'CER autocorrect':>15} {'words':>6}")
    for r in json.loads(proc.stdout):
        row = []
        for key in ("raw", "corrected"):
            got = [w.lower() for w in r[key]]
            cer = sum(edit_distance(g, w) for g, w in zip(got, words)) / letters
            row.append((cer, np.mean([g == w for g, w in zip(got, words)])))
        print(f"{r['mode']:<8} {r['holdMs']:>5} {r['signMs']:>5}   {row[0][0]:>8.1%} {row[0][1]:>10.1%}   "
              f"{row[1][0]:>15.1%} {row[1][1]:>6.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
