"""Gesture recognition: rules + custom ML."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.gesture_classifier import (
    ALL_LABELS,
    MODE_ALL,
    MODE_NUMBERS,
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
    Motion/sequence gestures first, then a confident model, then rules for
    labels the model never learned (phrases, digits), smoothed by majority vote.
    """

    SMOOTH_WINDOW = 5
    MODEL_MIN = 0.6  # same as web/src/recognizer.js
    RULE_CONFIDENCE = 0.62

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
            if _allowed(dyn_id, mode):
                self._history.clear()
                return dyn_id, _category_for(dyn_id), dyn_conf

        best = self._single(landmarks, handedness, mode)
        if best[0] is None:
            self._history.clear()
            return None, "none", 0.0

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

    def _single(self, landmarks: list[tuple], handedness: str, mode: str) -> tuple[str | None, float, str]:
        """One frame, no smoothing. Same order as the browser (web/src/recognizer.js):
        a confident model first, then rules only where the model is silent about
        a label it never learned. Measured by tools/eval_pipeline.py."""
        ml_id, ml_conf = self._ml.predict(landmarks, handedness)
        if ml_id and ml_conf >= self.MODEL_MIN and _allowed(ml_id, mode):
            return ml_id, ml_conf, _category_for(ml_id)

        rule_id, rule_cat = classify_gesture(landmarks, handedness, mode=mode)
        if not rule_id or not _allowed(rule_id, mode):
            return None, 0.0, "none"
        model = self._ml._model
        if model is not None and rule_id in set(map(str, model.classes_)):
            return None, 0.0, "none"
        return rule_id, self.RULE_CONFIDENCE, rule_cat


def _allowed(gesture_id: str, mode: str) -> bool:
    if mode == MODE_SPELL:
        return _category_for(gesture_id) in ("letter", "number")
    if mode == MODE_WORDS:
        return _category_for(gesture_id) == "phrase"
    if mode == MODE_NUMBERS:
        return _category_for(gesture_id) == "number"
    return True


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
