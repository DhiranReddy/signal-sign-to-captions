"""The Tasks detector's handedness must be converted to the legacy convention the data uses."""

from types import SimpleNamespace as NS

import pytest

pytest.importorskip("mediapipe")
from src.hand_tracker import to_pixel_hands  # noqa: E402


def test_handedness_is_flipped_and_coordinates_scaled():
    point = NS(x=0.5, y=0.25, z=-0.1)
    result = NS(
        hand_landmarks=[[point] * 21, [point] * 21],
        handedness=[[NS(category_name="Left")], [NS(category_name="Right")]],
    )
    hands = to_pixel_hands(result, 640, 480)
    assert [h["label"] for h in hands] == ["Right", "Left"]
    assert hands[0]["landmarks"][0] == (320.0, 120.0, -0.1)
