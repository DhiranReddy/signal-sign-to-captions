"""Utilities for storing and loading custom landmark datasets."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.landmark_features import landmarks_to_features_batch

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "gesture_landmarks.jsonl"


class DatasetError(RuntimeError):
    """Raised when the custom dataset is missing or invalid."""


def canonical_label(label: str) -> str:
    """Normalize labels to uppercase IDs used by the classifier."""
    return "_".join(label.strip().upper().split())


def _parse_landmarks(value: Any) -> list[tuple[float, float, float]]:
    if not isinstance(value, list) or len(value) != 21:
        raise DatasetError("Each sample must include 21 landmarks.")

    parsed: list[tuple[float, float, float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 3:
            raise DatasetError("Each landmark must be a 3-value list [x, y, z].")
        parsed.append((float(point[0]), float(point[1]), float(point[2])))
    return parsed


def append_sample(
    dataset_path: Path,
    *,
    label: str,
    handedness: str,
    landmarks: list[tuple[float, float, float]],
) -> None:
    """Append one labeled sample to the dataset."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": canonical_label(label),
        "handedness": handedness,
        "landmarks": [[float(x), float(y), float(z)] for x, y, z in landmarks],
    }
    with dataset_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def load_landmarks(
    dataset_path: Path | None = None,
    *,
    min_samples_per_label: int = 20,
    extra_datasets: list[Path] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int], Path]:
    """Load raw samples in file order: (landmarks (n,21,3), handedness, labels, counts, path)."""
    path = dataset_path or DATASET_PATH
    if not path.exists():
        raise DatasetError(
            f"Dataset not found at {path}. Use capture_gesture_dataset.py to collect samples."
        )

    all_paths = [path] + [p for p in (extra_datasets or []) if p.exists()]
    L: list[list[tuple[float, float, float]]] = []
    H: list[str] = []
    y: list[str] = []

    for current_path in all_paths:
        with current_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetError(f"Invalid JSON in {current_path} at line {line_number}: {exc}") from exc

                label_raw = str(record.get("label", "")).strip()
                if not label_raw:
                    raise DatasetError(f"Missing label in {current_path} at line {line_number}.")
                handedness = str(record.get("handedness", "Right")).strip() or "Right"
                L.append(_parse_landmarks(record.get("landmarks")))
                H.append(handedness if handedness in {"Left", "Right"} else "Right")
                y.append(canonical_label(label_raw))

    if not y:
        raise DatasetError(f"Dataset at {path} has no samples.")

    counts = Counter(y)
    kept = {label for label, count in counts.items() if count >= min_samples_per_label}
    if len(kept) < 2:
        raise DatasetError(
            "Need at least 2 labels with enough samples. "
            f"Current counts: {dict(counts)}"
        )

    mask = np.array([label in kept for label in y])
    labels = np.array(y)[mask]
    return (
        np.array(L, dtype=np.float64)[mask],
        np.array(H)[mask],
        labels,
        dict(Counter(labels.tolist())),
        path,
    )


def load_dataset(
    dataset_path: Path | None = None,
    *,
    min_samples_per_label: int = 20,
    extra_datasets: list[Path] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], Path]:
    """Load dataset from JSONL (plus optional extra JSONL files) and return feature matrix, labels, and counts."""
    L, H, y, counts, path = load_landmarks(
        dataset_path, min_samples_per_label=min_samples_per_label, extra_datasets=extra_datasets
    )
    return landmarks_to_features_batch(L, H), y, counts, path
