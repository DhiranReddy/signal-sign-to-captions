#!/usr/bin/env python3
"""
End-to-end accuracy of the shipped recognizers, not just the model.

Runs the real web/src/recognizer.js (model + rules + fusion) in Node over the
model's held-out photos and over synthetic between-sign poses, and reports
what a user would see captioned. The desktop app's Python fusion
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
import { readFileSync } from "node:fs";

const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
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
console.log(JSON.stringify(out));
"""


def run_recognizer(cases: list[dict]) -> dict[str, list]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
        (tmp / "driver.mjs").write_text(
            DRIVER
            % {
                "recognizer": (WEB / "src" / "recognizer.js").as_uri(),
                "classifier": (WEB / "src" / "classifier.js").as_uri(),
                "modes": json.dumps(list(MODES)),
            },
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["node", str(tmp / "driver.mjs"), str(tmp / "cases.json"),
             str(WEB / "public" / "model" / "gesture_mlp.json")],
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

    cases = [{"lm": lm.tolist(), "h": h} for lm, h in zip(L, H)]
    cases += [{"lm": lm.tolist(), "h": "Right"} for lm in T]
    out = run_recognizer(cases)
    # The desktop app (main.py) fuses the same way in Python; measure it too.
    desktop = EnsembleGestureRecognizer()
    for mode, py_mode in (("all", MODE_ALL), ("letters", MODE_SPELL)):
        out[f"desktop {mode}"] = [
            desktop._single([tuple(p) for p in c["lm"]], c["h"], py_mode)[0] for c in cases
        ]

    n = len(y)
    print(f"held-out photos: {n}   between-sign poses: {len(T)}\n")
    print(f"{'mode':<15} {'correct':>8} {'wrong':>8} {'silent':>8}   between-sign captioned")
    for mode in out:
        got = np.array(out[mode][:n], dtype=object)
        between = np.array(out[mode][n:], dtype=object)
        captioned = got != None  # noqa: E711 - elementwise on an object array
        print(
            f"{mode:<15} {np.mean(got == y):>8.1%} {np.mean(captioned & (got != y)):>8.1%} "
            f"{np.mean(~captioned):>8.1%}   {np.mean(between != None):.1%}"  # noqa: E711
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
