"""Hand landmark detection using MediaPipe Tasks and OpenCV."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

# The same model file the web app vendors; tools/vendor_runtime.py owns the URL
# and the committed SHA-256, so the desktop app and the browser run one model.
TASK_NAME = "hand_landmarker.task"


def landmarker_model_path() -> Path:
    """Path to hand_landmarker.task, downloaded and digest-checked on first use."""
    from tools.vendor_runtime import FILES, MANIFEST, VENDOR, digest, fetch

    path = VENDOR / TASK_NAME
    if not path.exists():
        print(f"Downloading {TASK_NAME} (one time, ~8 MB)...")
        fetch(FILES[TASK_NAME], path)
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"].get(TASK_NAME)
    if expected and digest(path) != expected:
        path.unlink()
        raise RuntimeError(f"{TASK_NAME} failed its SHA-256 check; deleted it, run again to refetch.")
    return path


def create_landmarker(*, video: bool, max_hands: int, min_confidence: float):
    """
    MediaPipe Tasks HandLandmarker. The legacy mp.solutions API this project
    used was removed from MediaPipe 0.10.30+, which is what a fresh install of
    requirements.txt resolves to.
    """
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(landmarker_model_path())),
        running_mode=RunningMode.VIDEO if video else RunningMode.IMAGE,
        num_hands=max_hands,
        min_hand_detection_confidence=min_confidence,
        min_hand_presence_confidence=min_confidence,
        min_tracking_confidence=0.6,
    )
    return HandLandmarker.create_from_options(options)


# The Tasks API labels handedness opposite to the legacy mp.solutions API that
# labelled every training sample (0 of 61 test photos agreed). Flipping here
# keeps one convention across datasets, models and rules; feeding the raw label
# mirrors every hand and dropped held-out accuracy from 93% to 18%.
_LEGACY_HANDEDNESS = {"Left": "Right", "Right": "Left"}


def to_pixel_hands(result, width: int, height: int) -> list[dict]:
    """Landmarker result -> [{"label", "landmarks": [(x_px, y_px, z), ...]}], legacy handedness."""
    hands = []
    for points, handedness in zip(result.hand_landmarks, result.handedness):
        hands.append(
            {
                "label": _LEGACY_HANDEDNESS.get(
                    handedness[0].category_name if handedness else "", "Unknown"
                ),
                "landmarks": [(p.x * width, p.y * height, p.z) for p in points],
            }
        )
    return hands


class HandTracker:
    """Wraps the MediaPipe hand landmarker for real-time landmark extraction."""

    def __init__(self, max_hands: int = 1, detection_confidence: float = 0.7):
        self._landmarker = create_landmarker(
            video=True, max_hands=max_hands, min_confidence=detection_confidence
        )
        self._last_ms = -1

    def process(
        self,
        frame_bgr: np.ndarray,
        *,
        draw_skeleton: bool = True,
    ) -> list[dict]:
        """Return pixel-space landmark lists for each detected hand."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # VIDEO mode requires strictly increasing timestamps.
        now_ms = max(int(time.monotonic() * 1000), self._last_ms + 1)
        self._last_ms = now_ms
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), now_ms
        )

        h, w = frame_bgr.shape[:2]
        hands = to_pixel_hands(result, w, h)
        if draw_skeleton:
            for hand in hands:
                pts = [(int(x), int(y)) for x, y, _ in hand["landmarks"]]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame_bgr, pts[a], pts[b], (0, 180, 255), 2)
                for p in pts:
                    cv2.circle(frame_bgr, p, 3, (0, 255, 0), -1)
        return hands

    def close(self) -> None:
        self._landmarker.close()
