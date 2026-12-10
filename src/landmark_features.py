"""Normalize hand landmarks into ML feature vectors, and augment them."""

from __future__ import annotations

import numpy as np

from src.constants import MIDDLE_MCP, WRIST

TIP_INDICES = [4, 8, 12, 16, 20]
FEATURE_LENGTH = 21 * 2 + 10  # wrist-centred x,y per landmark + pairwise tip distances

# ponytail: z is dropped. Capture stores x,y in pixels but z in MediaPipe's
# normalized units, so z/palm shifts with camera resolution: halving it cost the
# old 73-feature model 3 points, while dropping it gained 0.4 (5-fold
# contiguous CV). Re-add z once capture stores it in pixel units (z * width).


def landmarks_to_features_batch(landmarks: np.ndarray, handedness: np.ndarray) -> np.ndarray:
    """(n, 21, >=2) landmarks + (n,) "Left"/"Right" -> (n, 52) float32 features."""
    pts = np.asarray(landmarks, dtype=np.float64)[:, :, :2]
    centered = pts - pts[:, WRIST : WRIST + 1]
    palm = np.linalg.norm(centered[:, MIDDLE_MCP], axis=1)
    palm[palm < 1e-6] = 1.0
    centered = centered / palm[:, None, None]

    # Mirror x for consistent left/right features.
    centered[np.asarray(handedness) == "Left", :, 0] *= -1

    tips = centered[:, TIP_INDICES]
    dists = [
        np.linalg.norm(tips[:, i] - tips[:, j], axis=1)
        for i in range(len(TIP_INDICES))
        for j in range(i + 1, len(TIP_INDICES))
    ]
    return np.hstack([centered.reshape(len(pts), -1), np.stack(dists, axis=1)]).astype(np.float32)


def landmarks_to_features(landmarks: list[tuple], handedness: str) -> np.ndarray:
    """
    Convert 21 hand landmarks to a fixed-size feature vector.
    Wrist-centered, scale-normalized, handedness-aware.
    """
    return landmarks_to_features_batch(np.asarray([landmarks])[:, :, :3], np.array([handedness]))[0]


def augment_landmarks(
    landmarks: np.ndarray,
    rng: np.random.Generator,
    *,
    max_rotation_deg: float = 20.0,
    max_aspect: float = 0.1,
    jitter: float = 0.03,
) -> np.ndarray:
    """
    One random geometric variant per hand: in-plane rotation about the wrist,
    horizontal stretch (camera aspect / hand yaw) and per-joint jitter scaled to
    palm size. Done on landmarks, not features: noise added to the finished
    features distorts them in ways no real hand can (-3.2 points, measured),
    while this was +1.0 under 5-fold contiguous CV.
    """
    pts = np.array(landmarks, dtype=np.float64)
    n = len(pts)
    wrist = pts[:, WRIST : WRIST + 1, :2].copy()
    xy = pts[:, :, :2] - wrist

    angle = np.deg2rad(rng.uniform(-max_rotation_deg, max_rotation_deg, n))
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x, y = xy[:, :, 0].copy(), xy[:, :, 1].copy()
    xy[:, :, 0] = cos * x - sin * y
    xy[:, :, 1] = sin * x + cos * y
    xy[:, :, 0] *= rng.uniform(1 - max_aspect, 1 + max_aspect, n)[:, None]

    palm = np.linalg.norm(xy[:, MIDDLE_MCP], axis=1)
    xy += rng.normal(0.0, jitter, xy.shape) * palm[:, None, None]

    pts[:, :, :2] = xy + wrist
    return pts


def transition_poses(
    landmarks: np.ndarray,
    handedness: np.ndarray,
    labels: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Synthetic "between two signs" hands for the NO_SIGN class: blend two
    samples of different labels at 30-70% (40-60% and 45-55% measured no
    better). Returned as right-hand landmarks
    (left hands are mirrored first), wrist at the origin, palm length 100.
    """
    pts = np.array(landmarks, dtype=np.float64)[:, :, :2]
    pts = pts - pts[:, WRIST : WRIST + 1]
    palm = np.linalg.norm(pts[:, MIDDLE_MCP], axis=1)
    palm[palm < 1e-6] = 1.0
    pts = pts / palm[:, None, None] * 100.0
    pts[np.asarray(handedness) == "Left", :, 0] *= -1

    a = rng.integers(0, len(pts), count * 2)
    b = rng.integers(0, len(pts), count * 2)
    keep = np.asarray(labels)[a] != np.asarray(labels)[b]
    a, b = a[keep][:count], b[keep][:count]
    mix = rng.uniform(0.3, 0.7, len(a))[:, None, None]
    blended = mix * pts[a] + (1 - mix) * pts[b]
    return np.concatenate([blended, np.zeros((len(blended), 21, 1))], axis=2)
