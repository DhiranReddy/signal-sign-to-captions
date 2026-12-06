"""Temporal Sequence Neural Network for dynamic gestures (J, Z, WAVE_HELLO)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.constants import INDEX_TIP, PINKY_TIP, WRIST
from src.finger_geometry import get_detailed_finger_states, palm_size
from src.model_io import ModelError, load_model

SEQUENCE_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sequence_mlp.json"
WINDOW_SECONDS = 0.85
MIN_FRAMES = 6
NUM_STEPS = 8
FEATURES_PER_STEP = 16
SEQUENCE_FEATURE_LENGTH = NUM_STEPS * FEATURES_PER_STEP
COOLDOWN_SECONDS = 0.95
MIN_CONFIDENCE = 0.78
MIN_MARGIN = 0.25


@dataclass
class SequenceFrame:
    t: float
    ix: float
    iy: float
    px: float
    py: float
    wx: float
    wy: float
    palm: float
    states: list[str]
    two_hands: bool = False
    dx2: float = 0.0
    dy2: float = 0.0
    tip_dist: float = 0.0


def frames_to_sequence_features(frames: list[SequenceFrame]) -> np.ndarray:
    """
    Uniformly resample a variable-length landmark sequence into NUM_STEPS x 16
    1-hand + 2-hand relational kinematic features (length 128).
    Must stay byte-for-byte compatible with web/src/sequence.js.
    """
    n = len(frames)
    if n < 2:
        return np.zeros(SEQUENCE_FEATURE_LENGTH, dtype=np.float32)

    f0 = frames[0]
    palm0 = f0.palm if f0.palm >= 1.0 else 1.0
    out = np.zeros(SEQUENCE_FEATURE_LENGTH, dtype=np.float32)

    for step in range(NUM_STEPS):
        idx = int(round(step * (n - 1) / (NUM_STEPS - 1)))
        f = frames[idx]
        base = step * FEATURES_PER_STEP
        out[base + 0] = (f.ix - f0.ix) / palm0
        out[base + 1] = (f.iy - f0.iy) / palm0
        out[base + 2] = (f.px - f0.px) / palm0
        out[base + 3] = (f.py - f0.py) / palm0
        out[base + 4] = (f.wx - f0.wx) / palm0
        out[base + 5] = (f.wy - f0.wy) / palm0
        out[base + 6] = 1.0 if f.states[0] == "extended" else 0.0
        out[base + 7] = 1.0 if f.states[1] == "extended" else 0.0
        out[base + 8] = 1.0 if f.states[2] == "extended" else 0.0
        out[base + 9] = 1.0 if f.states[3] == "extended" else 0.0
        out[base + 10] = 1.0 if f.states[4] == "extended" else 0.0
        out[base + 11] = min(1.5, max(0.0, (f.t - f0.t) / WINDOW_SECONDS))
        if f.two_hands:
            out[base + 12] = 1.0
            out[base + 13] = f.dx2 / palm0
            out[base + 14] = f.dy2 / palm0
            out[base + 15] = min(4.0, max(0.0, f.tip_dist / palm0))

    return out


class SequenceGestureClassifier:
    """Sliding-window neural classifier for dynamic motion signs."""

    def __init__(self, model_path: Path | None = None) -> None:
        self._path = model_path or SEQUENCE_MODEL_PATH
        self._model = None
        self._metadata: dict[str, Any] = {}
        self.frames: deque[SequenceFrame] = deque()
        self.cooldown_until: float = 0.0
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            self._model, self._metadata = load_model(self._path)
        except ModelError:
            self._model = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        self.frames.clear()

    def predict_window(self, frames: list[SequenceFrame]) -> tuple[str | None, float]:
        if self._model is None or len(frames) < MIN_FRAMES:
            return None, 0.0

        feats = frames_to_sequence_features(frames)
        probs = self._model.predict_proba(feats.reshape(1, -1))[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        ordered = np.sort(probs)
        margin = float(ordered[-1] - ordered[-2]) if len(ordered) > 1 else conf
        label = str(self._model.classes_[idx])

        if label == "STATIC" or conf < MIN_CONFIDENCE or margin < MIN_MARGIN:
            return None, conf
        return label, conf

    def update(
        self,
        landmarks: list[tuple] | None,
        handedness: str,
        now: float | None = None,
        secondary_landmarks: list[tuple] | None = None,
    ) -> tuple[str, float] | None:
        if now is None:
            now = time.monotonic()

        if not landmarks or len(landmarks) < 21:
            self.reset()
            return None

        palm = palm_size(landmarks)
        if palm < 8:
            return None

        states = get_detailed_finger_states(landmarks, handedness)
        wrist = landmarks[WRIST]
        index_tip = landmarks[INDEX_TIP]
        pinky_tip = landmarks[PINKY_TIP]

        two_hands = bool(secondary_landmarks and len(secondary_landmarks) >= 21)
        dx2 = 0.0
        dy2 = 0.0
        tip_dist = 0.0
        if two_hands:
            w2 = secondary_landmarks[WRIST]
            i2 = secondary_landmarks[INDEX_TIP]
            dx2 = float(w2[0]) - float(wrist[0])
            dy2 = float(w2[1]) - float(wrist[1])
            tip_dist = float(np.hypot(float(i2[0]) - float(index_tip[0]), float(i2[1]) - float(index_tip[1])))

        self.frames.append(
            SequenceFrame(
                t=now,
                ix=float(index_tip[0]),
                iy=float(index_tip[1]),
                px=float(pinky_tip[0]),
                py=float(pinky_tip[1]),
                wx=float(wrist[0]),
                wy=float(wrist[1]),
                palm=float(palm),
                states=states,
                two_hands=two_hands,
                dx2=dx2,
                dy2=dy2,
                tip_dist=tip_dist,
            )
        )

        while self.frames and now - self.frames[0].t > WINDOW_SECONDS:
            self.frames.popleft()

        if now < self.cooldown_until or len(self.frames) < MIN_FRAMES:
            return None

        label, conf = self.predict_window(list(self.frames))
        if label is None:
            return None

        mapped = "HELLO" if label == "WAVE_HELLO" else label
        self.cooldown_until = now + COOLDOWN_SECONDS
        self.reset()
        return mapped, conf
