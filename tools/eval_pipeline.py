#!/usr/bin/env python3
"""
End-to-end accuracy of the shipped recognizers, not just the model.

Runs the real web/src/recognizer.js (model + rules + fusion) in Node over the
model's held-out photos and over synthetic between-sign poses, and reports
what a user would see captioned, also after teaching it the first 10 photos
of every letter (Teach Your Hand). The desktop app's Python fusion
(src/gesture_ensemble.py) is measured on the same cases. Use it before changing fusion order,
thresholds, rules or the model.

    python tools/eval_pipeline.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.custom_dataset import DatasetError, load_landmarks  # noqa: E402
from src.landmark_features import transition_poses  # noqa: E402
from src.model_io import load_model  # noqa: E402
from src.gesture_classifier import MODE_ALL, MODE_SPELL  # noqa: E402
from src.gesture_ensemble import EnsembleGestureRecognizer  # noqa: E402

WEB = ROOT / "web"
MODES = ("all", "letters")

DRIVER = """
import { Recognizer } from "%(recognizer)s";
import { GestureClassifier } from "%(classifier)s";
import { Calibration } from "%(calibration)s";
import { readFileSync } from "node:fs";

const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
};

const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
const TAUGHT = %(taught)s;
const classifier = new GestureClassifier(JSON.parse(readFileSync(process.argv[3], "utf8")));
const out = {};
for (const mode of %(modes)s) {
  const r = new Recognizer({ classifier, calibration: null, motion: null });
  r.setMode(mode);
  // Landmarks arrive in pixels, so width = height = 1 keeps them as they are.
  out[mode] = cases.map((c) =>
    r.recognizeFrame(c.lm.map(([x, y, z]) => ({ x, y, z })), c.h, 1, 1).label,
  );
}
// Teach Your Hand: the user records the first photos of each letter.
const calibration = new Calibration();
for (const i of JSON.parse(readFileSync(process.argv[4], "utf8"))) {
  calibration.add(cases[i].y, cases[i].lm.map(([x, y, z]) => ({ x, y, z })), cases[i].h);
}
const taught = new Recognizer({ classifier, calibration, motion: null });
taught.setMode("all");
out[TAUGHT] = cases.map((c) =>
  taught.recognizeFrame(c.lm.map(([x, y, z]) => ({ x, y, z })), c.h, 1, 1).label,
);
console.log(JSON.stringify(out));
"""


TEACH_PER_LETTER = 10
TAUGHT = f"all, {TEACH_PER_LETTER} taught/letter"


def run_recognizer(cases: list[dict], teach: list[int]) -> dict[str, list]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
        (tmp / "teach.json").write_text(json.dumps(teach), encoding="utf-8")
        (tmp / "driver.mjs").write_text(
            DRIVER
            % {
                "recognizer": (WEB / "src" / "recognizer.js").as_uri(),
                "classifier": (WEB / "src" / "classifier.js").as_uri(),
                "calibration": (WEB / "src" / "calibration.js").as_uri(),
                "taught": json.dumps(TAUGHT),
                "modes": json.dumps(list(MODES)),
            },
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["node", str(tmp / "driver.mjs"), str(tmp / "cases.json"),
             str(WEB / "public" / "model" / "gesture_mlp.json"), str(tmp / "teach.json")],
            capture_output=True, text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError("node driver failed:\n" + proc.stderr)
    return json.loads(proc.stdout)


def main() -> int:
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
    L, H, y = L[test], H[test], y[test]

    # Between-sign blends come out wrist-at-origin; place them in frame so the
    # pixel thresholds in the rules see a realistically placed hand.
    T = transition_poses(L, H, y, 1500, np.random.default_rng(7))
    T[:, :, 0] += 320
    T[:, :, 1] += 400

    cases = [{"lm": lm.tolist(), "h": h, "y": str(t)} for lm, h, t in zip(L, H, y)]
    cases += [{"lm": lm.tolist(), "h": "Right"} for lm in T]
    # Held-out rows are in recording order, so the first ones per letter are
    # what a user would record in Teach Your Hand before signing the rest.
    teach = [int(i) for label in np.unique(y) for i in np.flatnonzero(y == label)[:TEACH_PER_LETTER]]
    out = run_recognizer(cases, teach)
    # The desktop app (main.py) fuses the same way in Python; measure it too.
    desktop = EnsembleGestureRecognizer()
    for mode, py_mode in (("all", MODE_ALL), ("letters", MODE_SPELL)):
        out[f"desktop {mode}"] = [
            desktop._single([tuple(p) for p in c["lm"]], c["h"], py_mode)[0] for c in cases
        ]

    n = len(y)
    print(f"held-out photos: {n}   between-sign poses: {len(T)}\n")
    print(f"{'mode':<24} {'correct':>8} {'wrong':>8} {'silent':>8}   between-sign captioned")
    untaught = np.ones(n, dtype=bool)
    untaught[teach] = False
    for mode in out:
        got = np.array(out[mode][:n], dtype=object)
        if mode == TAUGHT:  # score only photos the user did not record
            got, y_mode = got[untaught], y[untaught]
        else:
            y_mode = y
        between = np.array(out[mode][n:], dtype=object)
        captioned = got != None  # noqa: E711 - elementwise on an object array
        print(
            f"{mode:<24} {np.mean(got == y_mode):>8.1%} {np.mean(captioned & (got != y_mode)):>8.1%} "
            f"{np.mean(~captioned):>8.1%}   {np.mean(between != None):.1%}"  # noqa: E711
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
