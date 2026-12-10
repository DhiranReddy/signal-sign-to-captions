#!/usr/bin/env python3
"""
Train the sliding-window Temporal Sequence Neural Network (J, Z, WAVE_HELLO, STATIC).

Builds biomechanical trajectory clips from real hand poses in data/gesture_landmarks.jsonl,
trains a StandardScaler + (64, 32) ReLU MLPClassifier, evaluates on a held-out split,
exports models/sequence_mlp.json, and publishes web/public/model/sequence_mlp.json.
"""

from __future__ import annotations

import argparse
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
from src.ml_gesture_model import contiguous_split  # noqa: E402
from src.model_io import save_model  # noqa: E402
from src.sequence_model import (  # noqa: E402
    SEQUENCE_MODEL_PATH,
    SequenceFrame,
    frames_to_sequence_features,
)
from tools.export_web_assets import WEB_ASSETS, export_model, stamp_model_version  # noqa: E402


SEQUENCE_DATASET_PATH = DATASET_PATH.parent / "gesture_sequences.jsonl"


def _fallback_poses() -> dict[str, list[tuple[list[tuple], str]]]:
    """Canonical neutral hand poses used when data/gesture_landmarks.jsonl is absent."""
    open_palm = [
        (480.0, 460.0, 0.0),
        (440.0, 435.0, 0.005), (412.0, 405.0, 0.008), (392.0, 378.0, 0.010), (376.0, 352.0, 0.012),
        (452.0, 372.0, 0.002), (444.0, 330.0, 0.004), (440.0, 302.0, 0.006), (437.0, 278.0, 0.008),
        (480.0, 364.0, 0.000), (480.0, 318.0, 0.002), (480.0, 288.0, 0.004), (480.0, 262.0, 0.006),
        (508.0, 370.0, -0.002), (514.0, 326.0, -0.001), (518.0, 298.0, 0.001), (521.0, 274.0, 0.003),
        (534.0, 384.0, -0.004), (546.0, 350.0, -0.003), (554.0, 328.0, -0.002), (560.0, 308.0, -0.001),
    ]

    def curl(hand: list[tuple], pairs: tuple[tuple[int, int], ...]) -> list[tuple]:
        out = list(hand)
        for tip, pip in pairs:
            px, py, pz = out[pip]
            out[tip] = (px, py + 26.0, pz)
        return out

    return {
        "I": [(curl(open_palm, ((4, 2), (8, 6), (12, 10), (16, 14))), "Right")],
        "D": [(curl(open_palm, ((4, 2), (12, 10), (16, 14), (20, 18))), "Right")],
        "B": [(list(open_palm), "Right")],
    }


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
    if not by_label:
        return _fallback_poses()
    return by_label


def load_real_sequences(path: Path | None = None) -> list[tuple[str, list[SequenceFrame]]]:
    """Load browser-exported motion clips from gesture_sequences.jsonl."""
    seq_path = path or SEQUENCE_DATASET_PATH
    clips: list[tuple[str, list[SequenceFrame]]] = []
    if not seq_path.exists():
        return clips
    with seq_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            label = str(rec.get("label", "")).upper().strip()
            raw_frames = rec.get("frames")
            if not label or not isinstance(raw_frames, list) or len(raw_frames) < 4:
                continue
            if label == "HELLO":
                label = "WAVE_HELLO"
            frames: list[SequenceFrame] = []
            for rf in raw_frames:
                if not isinstance(rf, dict) or not isinstance(rf.get("states"), list):
                    continue
                frames.append(
                    SequenceFrame(
                        t=float(rf.get("t", 0.0)) / 1000.0,
                        ix=float(rf["ix"]),
                        iy=float(rf["iy"]),
                        px=float(rf["px"]),
                        py=float(rf["py"]),
                        wx=float(rf["wx"]),
                        wy=float(rf["wy"]),
                        palm=float(rf.get("palm", 100.0)),
                        states=[str(s) for s in rf["states"][:5]],
                        two_hands=bool(rf.get("twoHands", False)),
                        dx2=float(rf.get("dx2", 0.0)),
                        dy2=float(rf.get("dy2", 0.0)),
                        tip_dist=float(rf.get("tipDist", 0.0)),
                    )
                )
            if len(frames) >= 4:
                clips.append((label, frames))
    return clips


def _animate_pose(
    pose: list[tuple],
    handedness: str,
    offsets: list[tuple[float, float]],
    duration: float,
    rng: np.random.Generator,
    noise_px: float = 1.5,
    override_states: list[str] | None = None,
    two_hand_rel: list[tuple[float, float, float]] | None = None,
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
        two_hands = two_hand_rel is not None
        dx2 = 0.0
        dy2 = 0.0
        tip_dist = 0.0
        if two_hands:
            rdx2, rdy2, rtip = two_hand_rel[i]
            dx2 = rdx2 + float(rng.normal(0.0, noise_px))
            dy2 = rdy2 + float(rng.normal(0.0, noise_px))
            tip_dist = max(0.0, rtip + float(rng.normal(0.0, noise_px)))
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
                two_hands=two_hands,
                dx2=dx2,
                dy2=dy2,
                tip_dist=tip_dist,
            )
        )
    return frames


def build_sequence_dataset(
    seed: int = 42,
    sequence_dataset_path: Path | None = None,
    real_clips: list[tuple[str, list[SequenceFrame]]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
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

    # 4. GOODBYE trajectories (open palm nodding vertically up-down >= 1.1 cycles, minimal X sweep)
    for k_bye in range(n_per_class):
        pose, handedness = wave_poses[int(rng.integers(0, len(wave_poses)))]
        palm = palm_size(pose)
        n_steps = int(rng.integers(6, 15))
        duration = float(rng.uniform(0.30, 0.84))
        amp_y = palm * float(rng.uniform(0.35, 0.85))
        cycles = float(rng.uniform(1.1, 2.1))
        phase = float(rng.uniform(0, 2 * np.pi))

        offsets = []
        for k in range(n_steps):
            u = k / (n_steps - 1)
            dx = amp_y * 0.08 * np.cos(2 * np.pi * cycles * u)
            dy = amp_y * np.sin(2 * np.pi * cycles * u + phase)
            offsets.append((float(dx), float(dy)))

        thumb_state = "extended" if (k_bye % 3 != 0) else "curled"
        states = [thumb_state, "extended", "extended", "extended", "extended"]
        clip = _animate_pose(pose, handedness, offsets, duration, rng, override_states=states)
        X_rows.append(frames_to_sequence_features(clip))
        y_rows.append("GOODBYE")

    # 5. STOP trajectories (2-hand ASL: dominant flat hand chops down onto stationary lower palm)
    for _ in range(n_per_class):
        pose, handedness = wave_poses[int(rng.integers(0, len(wave_poses)))]
        palm = palm_size(pose)
        n_steps = int(rng.integers(6, 15))
        duration = float(rng.uniform(0.28, 0.82))
        start_gap_y = palm * float(rng.uniform(1.05, 1.95))
        end_gap_y = palm * float(rng.uniform(0.08, 0.35))
        base_x = palm * float(rng.uniform(-0.35, 0.35))

        offsets = []
        two_rel = []
        for k in range(n_steps):
            u = k / (n_steps - 1)
            ease = min(1.0, u * 1.25)
            drop_y = (start_gap_y - end_gap_y) * ease
            cur_gap_y = start_gap_y - drop_y
            offsets.append((float(base_x * 0.1 * ease), float(drop_y)))
            tip_d = abs(cur_gap_y) * 0.72 + palm * 0.18
            two_rel.append((float(base_x), float(cur_gap_y), float(tip_d)))

        states = ["curled", "extended", "extended", "extended", "extended"]
        clip = _animate_pose(
            pose, handedness, offsets, duration, rng,
            override_states=states, two_hand_rel=two_rel,
        )
        X_rows.append(frames_to_sequence_features(clip))
        y_rows.append("STOP")

    # 6. MORE trajectories (2-hand ASL: both hands move horizontally inward to tap together)
    more_poses = poses.get("O", []) or poses.get("E", []) or all_poses
    for m_idx in range(n_per_class):
        pose, handedness = more_poses[int(rng.integers(0, len(more_poses)))]
        palm = palm_size(pose)
        n_steps = int(rng.integers(6, 15))
        duration = float(rng.uniform(0.28, 0.82))
        side = -1.0 if m_idx % 2 == 0 else 1.0
        start_sep = palm * float(rng.uniform(1.3, 2.6))
        end_sep = palm * float(rng.uniform(0.15, 0.52))
        tip_scale = float(rng.uniform(0.52, 1.05))
        double_tap = (m_idx % 3 == 0)

        offsets = []
        two_rel = []
        for k in range(n_steps):
            u = k / (n_steps - 1)
            if double_tap:
                conv = 1.0 - abs(np.cos(u * np.pi * 1.5)) * 0.55 if u > 0.35 else (u / 0.35)
                conv = min(1.0, max(0.0, conv))
            else:
                conv = min(1.0, u * 1.15)
            sep_x = start_sep - (start_sep - end_sep) * conv
            # Both hands move symmetrically inward toward center (when side=+1, hand1 moves +X right)
            dx1 = side * (start_sep - sep_x) * 0.5
            offsets.append((float(dx1), 0.0))
            two_rel.append((float(side * sep_x), float(palm * rng.uniform(-0.14, 0.14)), float(sep_x * tip_scale)))

        states = ["curled", "curled", "curled", "curled", "curled"]
        clip = _animate_pose(
            pose, handedness, offsets, duration, rng,
            override_states=states, two_hand_rel=two_rel,
        )
        X_rows.append(frames_to_sequence_features(clip))
        y_rows.append("MORE")

    # 7. STATIC negative examples: 1-hand & 2-hand stationary holds + monotonic raise/drift (no wave/chop/tap)
    for i in range(n_per_class * 3):
        mode = i % 6
        two_rel = None
        if mode == 0:
            pose, handedness = i_poses[int(rng.integers(0, len(i_poses)))]
            states = ["curled", "curled", "curled", "curled", "extended"]
        elif mode == 1:
            pose, handedness = z_poses[int(rng.integers(0, len(z_poses)))]
            states = ["curled", "extended", "curled", "curled", "curled"]
        elif mode == 2:
            pose, handedness = wave_poses[int(rng.integers(0, len(wave_poses)))]
            states = ["extended", "extended", "extended", "extended", "extended"]
        elif mode == 3:
            # 1-hand monotonic vertical entrance/exit drift (must NOT fire GOODBYE!)
            pose, handedness = wave_poses[int(rng.integers(0, len(wave_poses)))]
            states = ["extended", "extended", "extended", "extended", "extended"]
        elif mode == 4:
            # 2-hand stationary hold at various resting distances (must NOT fire STOP or MORE!)
            pose, handedness = all_poses[int(rng.integers(0, len(all_poses)))]
            states = None
            palm = palm_size(pose)
            n_steps = int(rng.integers(6, 15))
            duration = float(rng.uniform(0.25, 0.84))
            base_dx2 = palm * float(rng.uniform(-2.6, 2.6))
            base_dy2 = palm * float(rng.uniform(-1.5, 1.8))
            base_tip = float(np.hypot(base_dx2, base_dy2) * 0.85)
            drift_x = palm * float(rng.uniform(-0.10, 0.10))
            drift_y = palm * float(rng.uniform(-0.10, 0.10))
            offsets = [(drift_x * (k / (n_steps - 1)), drift_y * (k / (n_steps - 1))) for k in range(n_steps)]
            two_rel = [(base_dx2, base_dy2, base_tip) for _ in range(n_steps)]
            clip = _animate_pose(
                pose, handedness, offsets, duration, rng,
                noise_px=2.5, override_states=states, two_hand_rel=two_rel,
            )
            X_rows.append(frames_to_sequence_features(clip))
            y_rows.append("STATIC")
            continue
        else:
            pose, handedness = all_poses[int(rng.integers(0, len(all_poses)))]
            states = None

        palm = palm_size(pose)
        n_steps = int(rng.integers(6, 15))
        duration = float(rng.uniform(0.25, 0.84))
        if mode == 3:
            drift_x = palm * float(rng.uniform(-0.18, 0.18))
            drift_y = palm * float(rng.uniform(-0.85, 0.85))
        else:
            drift_x = palm * float(rng.uniform(-0.14, 0.14))
            drift_y = palm * float(rng.uniform(-0.14, 0.14))
        offsets = [
            (drift_x * (k / (n_steps - 1)), drift_y * (k / (n_steps - 1)))
            for k in range(n_steps)
        ]
        clip = _animate_pose(pose, handedness, offsets, duration, rng, noise_px=2.5, override_states=states)
        X_rows.append(frames_to_sequence_features(clip))
        y_rows.append("STATIC")

    # 8. Merge any real recorded motion clips from gesture_sequences.jsonl (repeat x4 for calibration weight)
    if real_clips is None:
        real_clips = load_real_sequences(sequence_dataset_path)
    for label, frames in real_clips:
        feat = frames_to_sequence_features(frames)
        for _ in range(4):
            X_rows.append(feat)
            y_rows.append(label)

    return np.array(X_rows, dtype=np.float32), np.array(y_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the 2-Hand Temporal Sequence Neural Network")
    parser.add_argument("--sequences", type=Path, default=None, help="Optional gesture_sequences.jsonl path")
    args = parser.parse_args()

    # Real clips are split BEFORE the 4x repetition, otherwise copies of one
    # clip land on both sides. The synthetic score only measures how well the
    # net learns the generator; real_clip_accuracy is the number that matters.
    real = load_real_sequences(args.sequences)
    real_train, real_test = real, []
    if real:
        tr, te = contiguous_split(np.array([lbl for lbl, _ in real]), 0.3)
        real_train, real_test = [real[i] for i in tr], [real[i] for i in te]

    X, y = build_sequence_dataset(seed=42, real_clips=real_train)
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(80, 40),
            activation="relu",
            max_iter=600,
            random_state=42,
            learning_rate_init=1e-3,
        ),
    )
    clf.fit(X_train, y_train)
    acc = float(np.mean(clf.predict(X_test) == y_test))
    cv = cross_val_score(clf, X, y_enc, cv=5, n_jobs=-1)
    known = [(lbl, fr) for lbl, fr in real_test if lbl in set(encoder.classes_)]
    real_acc = (
        float(np.mean(
            clf.predict(np.array([frames_to_sequence_features(fr) for _, fr in known]))
            == encoder.transform([lbl for lbl, _ in known])
        ))
        if known else None
    )

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": int(len(y)),
        "test_data": "synthetic trajectories from the clip generator",
        "test_accuracy": acc,
        "real_clip_count": len(real),
        "real_clip_test_count": len(known),
        "real_clip_accuracy": real_acc,
        "cv_accuracy_mean": float(cv.mean()),
        "cv_accuracy_std": float(cv.std()),
        "architecture": f"128 -> 80 (ReLU) -> 40 (ReLU) -> {len(encoder.classes_)} (Softmax)",
    }

    save_model(SEQUENCE_MODEL_PATH, clf, [str(c) for c in encoder.classes_], metadata)
    export_model(SEQUENCE_MODEL_PATH, WEB_ASSETS / "sequence_mlp.json")
    stamp_model_version()

    print(f"Sequence MLP saved   : {SEQUENCE_MODEL_PATH}")
    print(f"Exported web model   : {WEB_ASSETS / 'sequence_mlp.json'}")
    print(f"Synthetic accuracy   : {acc:.2%} ({len(y_test)} generated sequences; measures the generator, not real signing)")
    if real_acc is None:
        print("Real-clip accuracy   : n/a — record clips in the web app (Teach Your Hand) and pass --sequences")
    else:
        print(f"Real-clip accuracy   : {real_acc:.2%} ({len(known)} held-out recorded clips)  <- quote this one")
    print(f"5-fold CV accuracy   : {cv.mean():.2%} +/- {cv.std():.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
