"""Digits 0-9 by their ASL handshapes (same synthetic poses as web/test/digits.test.mjs)."""

from __future__ import annotations

from src.asl_numbers import classify_number
from src.gesture_classifier import MODE_NUMBERS, classify_gesture

OPEN = [(480, 460), (440, 435), (412, 405), (392, 378), (376, 352), (452, 372), (444, 330), (440, 302),
        (437, 278), (480, 364), (480, 318), (480, 288), (480, 262), (508, 370), (514, 326), (518, 298),
        (521, 274), (534, 384), (546, 350), (554, 328), (560, 308)]
F = {"i": (5, 6, 7, 8), "m": (9, 10, 11, 12), "r": (13, 14, 15, 16), "p": (17, 18, 19, 20)}


def spread(h):
    return [(480 + (x - 480) * (1.25 if k >= 5 else 1), y) for k, (x, y) in enumerate(h)]


def curl(h, fingers):
    o = list(h)
    for f in fingers:
        _, pip, dip, tip = F[f]
        o[tip] = (o[pip][0], o[pip][1] + 26)
        o[dip] = (o[pip][0], o[pip][1] + 14)
    return o


def tuck(h):
    o = list(h)
    o[3], o[4] = (470, 395), (492, 380)
    return o


def pinch(f):
    o = spread(OPEN)
    mcp, pip, dip, tip = F[f]
    meet = ((o[mcp][0] + 430) / 2, o[mcp][1] - 10)
    o[pip] = (o[mcp][0] - 4, o[mcp][1] - 26)
    o[dip] = (meet[0] + 8, meet[1] - 12)
    o[tip] = meet
    o[3] = (meet[0] - 22, meet[1] + 18)
    o[4] = (meet[0] - 3, meet[1] + 2)
    return o


def zero():
    o = list(OPEN)
    for k in (4, 8, 12, 16, 20):
        o[k] = (470 + (k % 5) * 4, 320)
    for k in (7, 11, 15, 19):
        o[k] = (480, 300)
    return o


DIGIT_POSES = {
    "0": zero(),
    "1": tuck(curl(OPEN, "mrp")),
    "2": tuck(spread(curl(OPEN, "rp"))),
    "3": spread(curl(OPEN, "rp")),
    "4": tuck(spread(OPEN)),
    "5": spread(OPEN),
    "6": pinch("p"),
    "7": pinch("r"),
    "8": pinch("m"),
    "9": pinch("i"),
}


def test_each_digit_handshape():
    for digit, pose in DIGIT_POSES.items():
        lm = [(x, y, 0.0) for x, y in pose]
        assert classify_number(lm, "Right") == digit, digit
        assert classify_gesture(lm, "Right", mode=MODE_NUMBERS) == (digit, "number"), digit
