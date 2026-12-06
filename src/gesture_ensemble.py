"""Gesture recognition: rules + custom ML."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.gesture_classifier import (
    ALL_LABELS,
    MODE_ALL,
    MODE_SPELL,
    MODE_WORDS,
    classify_gesture,
    gesture_to_text,
    is_single_char,
)
from src.ml_gesture_model import MLGestureClassifier
from src.motion_tracker import MotionTracker
from src.sequence_model import SequenceGestureClassifier


class EnsembleGestureRecognizer:
    """
    Combines rule-based, temporal sequence NN, and custom ML recognizers
    and picks the best match by confidence.
    """

    SMOOTH_WINDOW = 5

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        dataset_path: Path | None = None,
        sequence_model_path: Path | None = None,
    ) -> None:
        self._ml = MLGestureClassifier(model_path=model_path, dataset_path=dataset_path)
        self._sequence = SequenceGestureClassifier(model_path=sequence_model_path)
        self._motion = MotionTracker()
        self._history: list[tuple[str, float, str]] = []

    def close(self) -> None:
        return None

    def recognize(
        self,
        landmarks: list[tuple] | None,
        handedness: str,
        frame_bgr: np.ndarray | None,
        mode: str = MODE_ALL,
        now: float | None = None,
        secondary_landmarks: list[tuple] | None = None,
    ) -> tuple[str | None, str, float]:
        """
        Returns (gesture_id, category, confidence).
        category: phrase | letter | number | none
        """
        if not landmarks:
            self._history.clear()
            self._sequence.reset()
            self._motion.reset()
            return None, "none", 0.0

        dynamic = (
            self._sequence.update(landmarks, handedness, now=now, secondary_landmarks=secondary_landmarks)
            if self._sequence.ready
            else self._motion.update(landmarks, handedness, now=now)
        )
        if dynamic is not None:
            dyn_id, dyn_conf = dynamic
            dyn_cat = _category_for(dyn_id)
            if (
                mode == MODE_ALL
                or (mode == MODE_SPELL and dyn_cat in ("letter", "number"))
                or (mode == MODE_WORDS and dyn_cat == "phrase")
            ):
                self._history.clear()
                return dyn_id, dyn_cat, dyn_conf

        candidates: list[tuple[str, float, str]] = []

        rule_id, rule_cat = classify_gesture(landmarks, handedness, mode=mode)
        ml_classes = (
            set(map(str, self._ml._model.classes_))
            if self._ml._model is not None
            else set()
        )
        if rule_id:
            # Phrases outrank the A-Z-only MLP outside Spelling mode unless the
            # trained MLP explicitly learned that phrase label itself.
            rule_conf = (
                0.90
                if (rule_cat == "phrase" and mode != MODE_SPELL and rule_id not in ml_classes)
                else 0.62
            )
            candidates.append((rule_id, rule_conf, rule_cat))

        ml_id, ml_conf = self._ml.predict(landmarks, handedness)
        if ml_id:
            ml_cat = _category_for(ml_id)
            candidates.append((ml_id, ml_conf, ml_cat))

        if not candidates:
            self._history.clear()
            return None, "none", 0.0

        # Mode-based filtering/boost
        for i, (gid, conf, cat) in enumerate(candidates):
            if mode == MODE_SPELL and cat in ("letter", "number"):
                candidates[i] = (gid, conf + 0.08, cat)
            elif mode == MODE_WORDS and cat == "phrase":
                candidates[i] = (gid, conf + 0.08, cat)

        best = max(candidates, key=lambda c: c[1])
        self._history.append(best)
        if len(self._history) > self.SMOOTH_WINDOW:
            self._history.pop(0)

        # Temporal voting for stability
        if len(self._history) >= 3:
            ids = [h[0] for h in self._history]
            most_common = max(set(ids), key=ids.count)
            avg_conf = float(np.mean([h[1] for h in self._history if h[0] == most_common]))
            cat = next(h[2] for h in reversed(self._history) if h[0] == most_common)
            return most_common, cat, avg_conf

        return best[0], best[2], best[1]


def _category_for(gesture_id: str) -> str:
    if len(gesture_id) == 1 and gesture_id.isalpha():
        return "letter"
    if len(gesture_id) == 1 and gesture_id.isdigit():
        return "number"
    return "phrase"


def result_to_text(gesture_id: str | None) -> str | None:
    return gesture_to_text(gesture_id)


def is_letter_or_number(gesture_id: str | None, category: str) -> bool:
    if category in ("letter", "number"):
        return True
    text = gesture_to_text(gesture_id)
    return is_single_char(text)
