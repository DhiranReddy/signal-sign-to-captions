#!/usr/bin/env python3
"""
Train the sliding-window Temporal Sequence Neural Network (J, Z, WAVE_HELLO, STATIC).

Builds biomechanical trajectory clips from real hand poses in data/gesture_landmarks.jsonl,
trains a StandardScaler + (64, 32) ReLU MLPClassifier, evaluates on a held-out split,
exports models/sequence_mlp.json, and publishes web/public/model/sequence_mlp.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.constants import INDEX_TIP, PINKY_TIP, WRIST  # noqa: E402
from src.custom_dataset import DATASET_PATH  # noqa: E402
from src.finger_geometry import get_detailed_finger_states, palm_size  # noqa: E402
from src.model_io import save_model  # noqa: E402
from src.sequence_model import (  # noqa: E402
    SEQUENCE_MODEL_PATH,
    SequenceFrame,
    frames_to_sequence_features,
)
from tools.export_web_assets import WEB_ASSETS, export_model  # noqa: E402


def _load_real_poses() -> dict[str, list[tuple[list[tuple], str]]]:
    by_label: dict[str, list[tuple[list[tuple], str]]] = {}
    if DATASET_PATH.exists():
        with DATASET_PATH.open("r", encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                lbl = str(rec["label"]).upper()
                pts = [tuple(p) for p in rec["landmarks"]]
                if palm_size(pts) >= 8:
                    by_label.setdefault(lbl, []).append((pts, rec.get("handedness", "Right")))
    return by_label


def _animate_pose(
    pose: list[tuple],
    handedness: str,
    offsets: list[tuple[float, float]],
    duration: float,
    rng: np.random.Generator,
    noise_px: float = 1.5,
    override_states: list[str] | None = None,
) -> list[SequenceFrame]:
    palm = palm_size(pose)
    base_states = override_states or get_detailed_finger_states(pose, handedness)
    frames: list[SequenceFrame] = []
    n = len(offsets)
    for i, (dx, dy) in enumerate(offsets):
        t = (i / max(1, n - 1)) * duration
        jx = float(rng.normal(0.0, noise_px))
        jy = float(rng.normal(0.0, noise_px))
        wx = pose[WRIST][0] + dx + jx
        wy = pose[WRIST][1] + dy + jy
        ix = pose[INDEX_TIP][0] + dx + float(rng.normal(0.0, noise_px))
        iy = pose[INDEX_TIP][1] + dy + float(rng.normal(0.0, noise_px))
        px = pose[PINKY_TIP][0] + dx + float(rng.normal(0.0, noise_px))
        py = pose[PINKY_TIP][1] + dy + float(rng.normal(0.0, noise_px))
        frames.append(
            SequenceFrame(
                t=t,
                ix=ix,
                iy=iy,
                px=px,
                py=py,
                wx=wx,
                wy=wy,
                palm=palm,
                states=list(base_states),
            )
        )
    return frames


def build_sequence_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    poses = _load_real_poses()

    i_poses = poses.get("I", []) or poses.get("Y", [])
    z_poses = poses.get("D", []) or poses.get("Z", []) or poses.get("G", [])
    wave_poses = poses.get("B", []) or poses.get("C", [])
    all_poses = [item for lst in poses.values() for item in lst]

    X_rows: list[np.ndarray] = []
    y_rows: list[str] = []

    n_per_class = 900

    # 1. J trajectories (pinky extended, downward drop + lateral sweep + upward hook)
    for _ in range(n_per_class):
        pose, handedness = i_poses[int(rng.integers(0, len(i_poses)))]
        palm = palm_size(pose)
        n_steps = int(rng.integers(6, 15))
        duration = float(rng.uniform(0.25, 0.84))
        sign_x = float(rng.choice([-1.0, 1.0]))
        drop = palm * float(rng.uniform(0.40, 1.05))
        sweep = palm * float(rng.uniform(0.32, 0.85)) * sign_x
        hook = drop * float(rng.uniform(0.18, 0.45))

        offsets = []
        for k in range(n_steps):
            u = k / (n_steps - 1)
            if u < 0.5:
                s = u / 0.5
                offsets.append((0.08 * sweep * s, drop * s))
            else:
                s = (u - 0.5) / 0.5
                ang = s * (np.pi * 0.65)
                dx = sweep * (0.08 + 0.92 * np.sin(ang * 0.78))
                dy = drop - hook * (1.0 - np.cos(ang))
                offsets.append((float(dx), float(dy)))

        states = ["curled", "curled", "curled", "curled", "extended"]
        clip = _animate_pose(pose, handedness, offsets, duration, rng, override_states=states)
        X_rows.append(frames_to_sequence_features(clip))
        y_rows.append("J")

    # 2. Z trajectories (index extended, 3-segment zigzag)
    for _ in range(n_per_class):
        pose, handedness = z_poses[int(rng.integers(0, len(z_poses)))]
        palm = palm_size(pose)
        n_steps = int(rng.integers(6, 15))
        duration = float(rng.uniform(0.25, 0.84))
        sign_x = float(rng.choice([-1.0, 1.0]))
        width = palm * float(rng.uniform(0.50, 1.15)) * sign_x
        height = palm * float(rng.uniform(0.35, 0.95))

        offsets = []
        for k in range(n_steps):
            u = k / (n_steps - 1)
            if u < 1 / 3:
                s = u * 3
                offsets.append((width * s, height * 0.05 * s))
            elif u < 2 / 3:
                s = (u - 1 / 3) * 3
                offsets.append((width * (1 - s), height * (0.05 + 0.90 * s)))
            else:
                s = (u - 2 / 3) * 3
                offsets.append((width * s, height * (0.95 + 0.05 * s)))

        states = ["curled", "extended", "curled", "curled", "curled"]
        clip = _animate_pose(pose, handedness, offsets, duration, rng, override_states=states)
        X_rows.append(frames_to_sequence_features(clip))
        y_rows.append("Z")

    # 3. WAVE_HELLO trajectories (open palm oscillating horizontally)
    for k_wave in range(n_per_class):
        pose, handedness = wave_poses[int(rng.integers(0, len(wave_poses)))]
        palm = palm_size(pose)
        n_steps = int(rng.integers(6, 15))
        duration = float(rng.uniform(0.25, 0.84))
        amp = palm * float(rng.uniform(0.25, 0.90))
        cycles = float(rng.uniform(0.75, 2.0))
        phase = float(rng.uniform(0, 2 * np.pi))

        offsets = []
        for k in range(n_steps):
            u = k / (n_steps - 1)
            dx = amp * np.sin(2 * np.pi * cycles * u + phase)
            dy = amp * 0.1 * np.cos(2 * np.pi * cycles * u)
            offsets.append((float(dx), float(dy)))

        thumb_state = "extended" if (k_wave % 4 != 0) else "curled"
        states = [thumb_state, "extended", "extended", "extended", "extended"]
        clip = _animate_pose(pose, handedness, offsets, duration, rng, override_states=states)
        X_rows.append(frames_to_sequence_features(clip))
        y_rows.append("WAVE_HELLO")

    # 4. STATIC negative examples: stationary holds + slight drift across all poses, plus non-motion drifts of I/1/B
    for i in range(n_per_class * 2):
        mode = i % 4
        if mode == 0:
            pose, handedness = i_poses[int(rng.integers(0, len(i_poses)))]
            states = ["curled", "curled", "curled", "curled", "extended"]
        elif mode == 1:
            pose, handedness = z_poses[int(rng.integers(0, len(z_poses)))]
            states = ["curled", "extended", "curled", "curled", "curled"]
        elif mode == 2:
            pose, handedness = wave_poses[int(rng.integers(0, len(wave_poses)))]
            states = ["extended", "extended", "extended", "extended", "extended"]
        else:
            pose, handedness = all_poses[int(rng.integers(0, len(all_poses)))]
            states = None

        palm = palm_size(pose)
        n_steps = int(rng.integers(6, 15))
        duration = float(rng.uniform(0.25, 0.84))
        drift_x = palm * float(rng.uniform(-0.14, 0.14))
        drift_y = palm * float(rng.uniform(-0.14, 0.14))
        offsets = [
            (drift_x * (k / (n_steps - 1)), drift_y * (k / (n_steps - 1)))
            for k in range(n_steps)
        ]
        clip = _animate_pose(pose, handedness, offsets, duration, rng, noise_px=2.5, override_states=states)
        X_rows.append(frames_to_sequence_features(clip))
        y_rows.append("STATIC")

    return np.array(X_rows, dtype=np.float32), np.array(y_rows)


def main() -> int:
    X, y = build_sequence_dataset(seed=42)
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=600,
            random_state=42,
            learning_rate_init=1e-3,
        ),
    )
    clf.fit(X_train, y_train)
    acc = float(np.mean(clf.predict(X_test) == y_test))
    cv = cross_val_score(clf, X, y_enc, cv=5, n_jobs=-1)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": int(len(y)),
        "test_accuracy": acc,
        "cv_accuracy_mean": float(cv.mean()),
        "cv_accuracy_std": float(cv.std()),
        "architecture": "96 -> 64 (ReLU) -> 32 (ReLU) -> 4 (Softmax)",
    }

    save_model(SEQUENCE_MODEL_PATH, clf, [str(c) for c in encoder.classes_], metadata)
    export_model(SEQUENCE_MODEL_PATH, WEB_ASSETS / "sequence_mlp.json")

    print(f"Sequence MLP saved   : {SEQUENCE_MODEL_PATH}")
    print(f"Exported web model   : {WEB_ASSETS / 'sequence_mlp.json'}")
    print(f"Held-out accuracy    : {acc:.2%} ({len(y_test)} test sequences)")
    print(f"5-fold CV accuracy   : {cv.mean():.2%} +/- {cv.std():.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
