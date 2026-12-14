"""ASL number signs 0-9."""

from __future__ import annotations

from src.constants import INDEX_TIP, MIDDLE_TIP, PINKY_TIP, RING_TIP, THUMB_TIP
from src.finger_geometry import (
    all_fingertips_touch,
    count_extended,
    get_detailed_finger_states,
    index_middle_spread,
    fingertips_pinch,
)


def classify_number(landmarks: list[tuple], handedness: str) -> str | None:
    """
    Return digit 0-9 ID or None, by the standard ASL handshapes.

    6-9 touch the thumb to one fingertip with the other three fingers up
    (6 pinky, 7 ring, 8 middle, 9 index); they are checked first because a
    pinch is the most specific cue. 0, 2, 4 and 9 share their handshape with
    the letters O, V, B and F, so they are only reachable in Numbers mode.
    Mirrored by classifyNumber in web/src/rules.js.
    """
    s = get_detailed_finger_states(landmarks, handedness)
    thumb, index, middle, ring, pinky = s
    up = [f == "extended" for f in s[1:]]  # index, middle, ring, pinky
    ext = count_extended(s)

    if all_fingertips_touch(landmarks):
        return "0"

    for digit, tip, finger in (("6", PINKY_TIP, 3), ("7", RING_TIP, 2), ("8", MIDDLE_TIP, 1), ("9", INDEX_TIP, 0)):
        others_up = all(up[k] for k in range(4) if k != finger)
        if others_up and fingertips_pinch(landmarks, THUMB_TIP, tip, ratio=0.35):
            return digit

    if index == "extended" and ext == 1 and thumb != "extended":
        return "1"
    if (
        index == "extended" and middle == "extended" and ext == 2
        and thumb != "extended" and index_middle_spread(landmarks)
    ):
        return "2"
    if thumb == "extended" and index == "extended" and middle == "extended" and ext == 2:
        return "3"
    if ext == 4 and thumb != "extended":
        return "4"
    if ext == 4 and thumb == "extended":
        return "5"
    return None
