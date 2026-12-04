"""Dynamic motion-gesture tracker for trajectories across time (J, Z, wave HELLO)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

from src.constants import INDEX_TIP, PINKY_TIP, WRIST
from src.finger_geometry import count_extended, get_detailed_finger_states, palm_size

WINDOW_SECONDS = 0.85
MIN_FRAMES = 6
COOLDOWN_SECONDS = 0.95


@dataclass
class _MotionFrame:
    t: float
    ix: float
    iy: float
    px: float
    py: float
    wx: float
    states: list[str]


class MotionTracker:
    """Tracks wrist/fingertip trajectories in palm-normalized pixel coordinates."""

    def __init__(self) -> None:
        self.frames: deque[_MotionFrame] = deque()
        self.cooldown_until: float = 0.0

    def reset(self) -> None:
        self.frames.clear()

    def update(
        self,
        landmarks: list[tuple] | None,
        handedness: str,
        now: float | None = None,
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

        self.frames.append(
            _MotionFrame(
                t=now,
                ix=index_tip[0] / palm,
                iy=index_tip[1] / palm,
                px=pinky_tip[0] / palm,
                py=pinky_tip[1] / palm,
                wx=wrist[0] / palm,
                states=states,
            )
        )

        while self.frames and now - self.frames[0].t > WINDOW_SECONDS:
            self.frames.popleft()

        if now < self.cooldown_until or len(self.frames) < MIN_FRAMES:
            return None

        for detector in (self._detect_j, self._detect_z, self._detect_wave):
            hit = detector()
            if hit is not None:
                self.cooldown_until = now + COOLDOWN_SECONDS
                self.reset()
                return hit

        return None

    def _detect_j(self) -> tuple[str, float] | None:
        recent = list(self.frames)
        match_count = sum(
            1
            for f in recent
            if f.states[4] == "extended"
            and f.states[1] != "extended"
            and f.states[2] != "extended"
            and f.states[3] != "extended"
        )
        if match_count < (len(recent) * 0.65):
            return None

        max_y = max(f.py for f in recent)
        max_y_idx = max(range(len(recent)), key=lambda i: recent[i].py)
        min_x = min(f.px for f in recent)
        max_x = max(f.px for f in recent)

        drop = max_y - recent[0].py
        x_span = max_x - min_x
        hook_up = max_y - recent[-1].py

        if 1 < max_y_idx < len(recent) - 1 and drop >= 0.35 and x_span >= 0.28 and hook_up >= 0.08:
            return ("J", 0.92)
        return None

    def _detect_z(self) -> tuple[str, float] | None:
        recent = list(self.frames)
        match_count = sum(
            1
            for f in recent
            if f.states[1] == "extended"
            and f.states[2] != "extended"
            and f.states[3] != "extended"
            and f.states[4] != "extended"
        )
        if match_count < (len(recent) * 0.65):
            return None

        min_x = min(f.ix for f in recent)
        max_x = max(f.ix for f in recent)
        min_y = min(f.iy for f in recent)
        max_y = max(f.iy for f in recent)

        reversals = 0
        last_dir = 0
        for i in range(1, len(recent)):
            dx = recent[i].ix - recent[i - 1].ix
            if abs(dx) >= 0.06:
                direction = 1 if dx > 0 else -1
                if last_dir != 0 and direction != last_dir:
                    reversals += 1
                last_dir = direction

        x_span = max_x - min_x
        y_span = max_y - min_y
        downward_trend = recent[-1].iy - recent[0].iy

        if reversals >= 2 and x_span >= 0.45 and y_span >= 0.25 and downward_trend >= 0.1:
            return ("Z", 0.92)
        return None

    def _detect_wave(self) -> tuple[str, float] | None:
        recent = list(self.frames)
        open_count = sum(1 for f in recent if count_extended(f.states) >= 4)
        if open_count < (len(recent) * 0.7):
            return None

        min_wx = min(f.wx for f in recent)
        max_wx = max(f.wx for f in recent)

        reversals = 0
        last_dir = 0
        for i in range(1, len(recent)):
            dx = recent[i].wx - recent[i - 1].wx
            if abs(dx) >= 0.08:
                direction = 1 if dx > 0 else -1
                if last_dir != 0 and direction != last_dir:
                    reversals += 1
                last_dir = direction

        if reversals >= 2 and (max_wx - min_wx) >= 0.45:
            return ("HELLO", 0.94)
        return None
