#!/usr/bin/env python3
"""
Report whether a trained gesture model is usable.

A classifier that collapses onto one label looks fine by every smoke test but
is useless in the app, so measure it directly: probe with many perturbed hands
and report the prediction spread.

    python tools/diagnose_model.py [--profile NAME]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.landmark_features import landmarks_to_features  # noqa: E402
from src.ml_gesture_model import REJECT_LABEL, summarize_weak_classes  # noqa: E402
from src.model_io import ModelError, load_model  # noqa: E402
from src.profile_paths import model_path_for_profile  # noqa: E402
from src.sequence_model import SEQUENCE_MODEL_PATH  # noqa: E402
from tests.conftest import OPEN_PALM  # noqa: E402

N_PROBES = 3000
# Only flag severe collapse. The probes are perturbed open palms, not a uniform
# sample of hand shapes, so a healthy model legitimately never emits some labels
# for them — that alone is not evidence of a problem.
COLLAPSE_SHARE = 0.40
MIN_TEST_ACCURACY = 0.70
MIN_CLASS_F1 = 0.70


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose a gesture model")
    parser.add_argument("--profile", default="default")
    parser.add_argument("--probes", type=int, default=N_PROBES)
    parser.add_argument("--min-class-f1", type=float, default=MIN_CLASS_F1)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable diagnostics JSON")
    args = parser.parse_args()

    path = model_path_for_profile(args.profile)
    if not path.exists():
        print(f"No model at {path}.")
        return 1

    try:
        clf, metadata = load_model(path)
    except ModelError as exc:
        print(exc)
        return 1
    encoder = clf
    rng = np.random.default_rng(0)

    base = np.array(OPEN_PALM, dtype=float)
    rows = []
    for _ in range(args.probes):
        hand = base.copy()
        hand[:, :2] += rng.normal(0, 55, size=(21, 2))
        hand[:, 0] += rng.normal(0, 120)
        hand[:, 1] += rng.normal(0, 90)
        rows.append(landmarks_to_features([tuple(p) for p in hand], "Right"))

    probs = clf.predict_proba(np.array(rows, dtype=np.float32))
    # Rejecting a random noisy hand as NO_SIGN is correct behaviour, not
    # collapse: only probes captioned as a real label count toward it.
    all_counts = Counter(encoder.classes_[i] for i in probs.argmax(1))
    rejected = all_counts.pop(REJECT_LABEL, 0)
    counts = all_counts or Counter({REJECT_LABEL: 0})
    top_label, top_count = counts.most_common(1)[0]
    share = top_count / len(probs)
    ordered = np.sort(probs, axis=1)
    never = [c for c in encoder.classes_ if c not in counts and c != REJECT_LABEL]

    accuracy = metadata.get("test_accuracy")
    weakest = metadata.get("weakest_classes") or summarize_weak_classes(
        metadata.get("classification_report"), limit=5
    )
    # Judge letters on cross-validated F1 when available: the single held-out
    # block has ~60 rows per letter, so one hard session swings it by 10 points.
    all_classes = summarize_weak_classes(
        metadata.get("cv_classification_report") or metadata.get("classification_report"),
        limit=0,
    )
    below_floor = [w for w in all_classes if w["f1"] < args.min_class_f1]
    confusions = metadata.get("top_confusions") or []

    collapsed = share > COLLAPSE_SHARE
    # Only a degenerate model fails the run. Weak letters are reported (and
    # annotated in CI) but pass: they are fixed by recording data, and a gate
    # that stays red until then would hide every other regression.
    fails = collapsed or (accuracy is not None and accuracy < MIN_TEST_ACCURACY)
    if accuracy is None:
        healthy = not collapsed and not below_floor
        verdict = ("NO ACCURACY DATA — probes look reasonable" if healthy
                   else "MODEL IS DEGENERATE — do not rely on it")
    else:
        degenerate = accuracy < MIN_TEST_ACCURACY or collapsed
        healthy = not degenerate and not below_floor
        if healthy:
            verdict = "MODEL LOOKS USABLE"
        elif degenerate:
            verdict = "MODEL IS DEGENERATE — do not rely on it"
        else:
            verdict = ("WEAK LETTERS — usable overall, but the letters above miss "
                       "the F1 floor; record more samples of them")

    seq_summary = None
    seq_ok = True
    if SEQUENCE_MODEL_PATH.exists():
        try:
            seq_clf, seq_meta = load_model(SEQUENCE_MODEL_PATH)
        except ModelError as exc:
            if args.json:
                print(json.dumps({"healthy": False, "sequence_error": str(exc)}, indent=2))
            else:
                print(f"\nsequence model error   : {exc}")
            return 1
        seq_acc = seq_meta.get("test_accuracy")
        seq_weak = seq_meta.get("weakest_classes") or summarize_weak_classes(
            seq_meta.get("classification_report"), limit=4
        )
        seq_below = [
            w for w in summarize_weak_classes(seq_meta.get("classification_report"), limit=0)
            if w["f1"] < args.min_class_f1
        ]
        seq_ok = (
            seq_clf.n_features_in_ == 128
            and len(seq_clf.classes_) >= 4
            and (seq_acc is None or seq_acc >= MIN_TEST_ACCURACY)
            and not seq_below
        )
        seq_summary = {
            "path": str(SEQUENCE_MODEL_PATH),
            "n_features": int(seq_clf.n_features_in_),
            "classes": len(seq_clf.classes_),
            "test_accuracy": seq_acc,
            "weakest_classes": seq_weak,
            "below_min_class_f1": seq_below,
            "healthy": bool(seq_ok),
        }

    if args.json:
        payload = {
            "healthy": bool(healthy and seq_ok),
            "model": {
                "path": str(path),
                "labels": len(encoder.classes_),
                "sample_count": metadata.get("sample_count"),
                "test_accuracy": accuracy,
                "probes": len(probs),
                "distinct_predictions": len(counts),
                "top_label": str(top_label),
                "top_share": round(float(share), 4),
                "rejected_share": round(rejected / len(probs), 4),
                "mean_top_probability": round(float(ordered[:, -1].mean()), 4),
                "unseen_on_probes": list(map(str, never)),
                "weakest_classes": weakest,
                "below_min_class_f1": below_floor,
                "top_confusions": confusions,
                "verdict": verdict,
            },
            "sequence_model": seq_summary,
        }
        print(json.dumps(payload, indent=2))
        return 0 if (not fails and seq_ok) else 1

    print(f"model                  : {path}")
    print(f"labels                 : {len(encoder.classes_)}")
    if accuracy is not None:
        print(f"held-out accuracy      : {accuracy:.1%}  "
              f"({metadata.get('sample_count', '?')} samples)")
    else:
        print("held-out accuracy      : unknown (model has no training metadata)")
    if weakest:
        weak_str = ", ".join(
            f"{w['label']}={w['f1']:.3f} (r={w['recall']:.2f}, n={w['support']})"
            for w in weakest
        )
        print(f"weakest classes (F1)   : {weak_str}")
    if confusions:
        conf_str = ", ".join(
            f"{c['true']}->{c['predicted']} ({c['count']})" for c in confusions[:4]
        )
        print(f"top confusion pairs    : {conf_str}")

    print(f"\nsynthetic probes       : {len(probs)}")
    print(f"distinct predictions   : {len(counts)}")
    print(f"rejected as NO_SIGN    : {rejected / len(probs):.1%} of probes")
    print(f"most common label      : {top_label} ({share:.1%} of probes)")
    print(f"mean top probability   : {ordered[:, -1].mean():.3f}")
    if never:
        print(f"unseen on probes ({len(never)}) : {' '.join(map(str, never))}")
        print("  (probes are perturbed open palms, so this is weak evidence)")

    if collapsed:
        print(f"\ncollapse: {share:.0%} of probes map to one label "
              f"(limit {COLLAPSE_SHARE:.0%})")
    if below_floor:
        flagged = ", ".join(f"{w['label']} ({w['f1']:.2f})" for w in below_floor)
        print(f"\nweak class alert: F1 below {args.min_class_f1:.2f} for {flagged}")
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::warning title=Weak letters::F1 below {args.min_class_f1:.2f} for {flagged}")

    print(f"\n{verdict}")
    if fails:
        return 1

    if seq_summary is not None:
        seq_acc = seq_summary["test_accuracy"]
        print(
            f"\nsequence model         : {SEQUENCE_MODEL_PATH} "
            f"({seq_summary['n_features']} feats, {seq_summary['classes']} classes, "
            f"acc={f'{seq_acc:.1%}' if seq_acc is not None else '?'})"
        )
        if seq_summary["weakest_classes"]:
            sw = ", ".join(f"{w['label']}={w['f1']:.3f}" for w in seq_summary["weakest_classes"])
            print(f"sequence weakest (F1)  : {sw}")
        if not seq_ok:
            print("SEQUENCE MODEL UNHEALTHY")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
