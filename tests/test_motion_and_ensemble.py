"""Tests for Python dynamic MotionTracker and EnsembleGestureRecognizer."""

from __future__ import annotations

from src.gesture_classifier import MODE_ALL, MODE_SPELL, MODE_WORDS
from src.gesture_ensemble import EnsembleGestureRecognizer
from src.motion_tracker import MotionTracker
from src.sequence_model import SequenceGestureClassifier
from tests.conftest import OPEN_PALM


def _pinky_up_pose() -> list[tuple[float, float, float]]:
    hand = list(OPEN_PALM)
    # Curl thumb, index, middle, ring; keep pinky extended
    for tip, pip in ((4, 2), (8, 6), (12, 10), (16, 14)):
        px, py, pz = hand[pip]
        hand[tip] = (px, py + 26.0, pz)
    return hand


def _index_up_pose() -> list[tuple[float, float, float]]:
    hand = list(OPEN_PALM)
    for tip, pip in ((4, 2), (12, 10), (16, 14), (20, 18)):
        px, py, pz = hand[pip]
        hand[tip] = (px, py + 26.0, pz)
    return hand


def test_motion_tracker_j_z_wave():
    tracker = MotionTracker()
    base_i = _pinky_up_pose()

    # Stationary pinky-up should not trigger J
    for i in range(8):
        assert tracker.update(base_i, "Left", now=1.0 + i * 0.04) is None

    # Tracing a J path triggers J
    j_offsets = [(0, 0), (0, 22), (0, 44), (-10, 58), (-28, 62), (-42, 50), (-50, 34)]
    hit_j = None
    for i, (dx, dy) in enumerate(j_offsets):
        frame = [(x + dx, y + dy, z) for x, y, z in base_i]
        res = tracker.update(frame, "Left", now=2.0 + i * 0.05)
        if res:
            hit_j = res
    assert hit_j is not None and hit_j[0] == "J"

    # Tracing a Z path triggers Z
    base_1 = _index_up_pose()
    z_offsets = [(0, 0), (35, 0), (70, 2), (35, 25), (0, 48), (35, 50), (72, 52)]
    hit_z = None
    for i, (dx, dy) in enumerate(z_offsets):
        frame = [(x + dx, y + dy, z) for x, y, z in base_1]
        res = tracker.update(frame, "Left", now=4.0 + i * 0.05)
        if res:
            hit_z = res
    assert hit_z is not None and hit_z[0] == "Z"

    # Waving open palm triggers HELLO
    wave_dx = [0, 35, 70, 30, -10, 25, 65]
    hit_wave = None
    for i, dx in enumerate(wave_dx):
        frame = [(x + dx, y, z) for x, y, z in OPEN_PALM]
        res = tracker.update(frame, "Left", now=6.0 + i * 0.05)
        if res:
            hit_wave = res
    assert hit_wave is not None and hit_wave[0] == "HELLO"


def test_ensemble_fusion_matches_browser_policy():
    ensemble = EnsembleGestureRecognizer()

    # A confident model outranks rule phrases, as in web/src/recognizer.js.
    ensemble._ml.predict = lambda lm, h: ("B", 0.85)  # type: ignore[method-assign]
    assert ensemble._single(OPEN_PALM, "Left", MODE_ALL) == ("B", 0.85, "letter")
    # ...but a letter is not allowed in Words mode, so the HELLO rule answers.
    assert ensemble._single(OPEN_PALM, "Left", MODE_WORDS)[0] == "HELLO"

    # Model silent: rules fill in only labels the model never learned.
    ensemble._ml.predict = lambda lm, h: (None, 0.3)  # type: ignore[method-assign]
    assert ensemble._single(OPEN_PALM, "Left", MODE_ALL)[0] == "HELLO"
    assert ensemble._single(OPEN_PALM, "Left", MODE_SPELL)[0] == "5"  # digits are rules-only

    # An unsure model (below MODEL_MIN) is ignored; the rules answer instead.
    ensemble._ml.predict = lambda lm, h: ("B", 0.55)  # type: ignore[method-assign]
    assert ensemble._single(OPEN_PALM, "Left", MODE_SPELL)[0] == "5"


def test_python_sequence_neural_network():
    seq = SequenceGestureClassifier()
    assert seq.ready
    base_i = _pinky_up_pose()

    for i in range(8):
        assert seq.update(base_i, "Left", now=1.0 + i * 0.05) is None

    j_offsets = [(0, 0), (0, 22), (0, 44), (-10, 58), (-28, 62), (-42, 50), (-50, 34)]
    hit_j = None
    for i, (dx, dy) in enumerate(j_offsets):
        frame = [(x + dx, y + dy, z) for x, y, z in base_i]
        res = seq.update(frame, "Left", now=2.0 + i * 0.06)
        if res:
            hit_j = res
    assert hit_j is not None and hit_j[0] == "J"

    base_1 = _index_up_pose()
    z_offsets = [(0, 0), (35, 0), (70, 2), (35, 25), (0, 48), (35, 50), (72, 52)]
    hit_z = None
    for i, (dx, dy) in enumerate(z_offsets):
        frame = [(x + dx, y + dy, z) for x, y, z in base_1]
        res = seq.update(frame, "Left", now=4.0 + i * 0.06)
        if res:
            hit_z = res
    assert hit_z is not None and hit_z[0] == "Z"

    # Two-hand stationary hands must NOT trigger STOP or MORE
    second_static = [(x + 190.0, y + 40.0, z) for x, y, z in OPEN_PALM]
    for i in range(8):
        assert seq.update(OPEN_PALM, "Left", now=6.0 + i * 0.06, secondary_landmarks=second_static) is None

    # Two-hand STOP: dominant open hand chops down onto lower palm
    seq.reset()
    hit_stop = None
    for i in range(8):
        u = i / 7.0
        dy_drop = u * 110.0
        primary = [(x, y + dy_drop, z) for x, y, z in OPEN_PALM]
        secondary = [(x, y + 135.0, z) for x, y, z in OPEN_PALM]
        res = seq.update(primary, "Left", now=8.0 + i * 0.06, secondary_landmarks=secondary)
        if res:
            hit_stop = res
    assert hit_stop is not None and hit_stop[0] == "STOP"

    # Two-hand MORE: gathered fists/hands converge laterally to tap together
    seq.reset()
    fist = list(OPEN_PALM)
    for tip, pip in ((4, 2), (8, 6), (12, 10), (16, 14), (20, 18)):
        px, py, pz = fist[pip]
        fist[tip] = (px, py + 26.0, pz)
    hit_more = None
    for i in range(8):
        u = i / 7.0
        half_sep = 110.0 * (1.0 - u * 0.85)
        primary = [(x - half_sep, y, z) for x, y, z in fist]
        secondary = [(x + half_sep, y, z) for x, y, z in fist]
        res = seq.update(primary, "Left", now=10.0 + i * 0.06, secondary_landmarks=secondary)
        if res:
            hit_more = res
    assert hit_more is not None and hit_more[0] == "MORE"


def test_load_real_sequences_ingestion(tmp_path):
    import json
    from tools.train_sequence_model import build_sequence_dataset, load_real_sequences

    seq_file = tmp_path / "gesture_sequences.jsonl"
    clip = {
        "label": "HELLO",
        "type": "sequence",
        "frames": [
            {
                "t": k * 70,
                "ix": 440 + k * 14,
                "iy": 280,
                "px": 560 + k * 14,
                "py": 308,
                "wx": 480 + k * 14,
                "wy": 460,
                "palm": 96.0,
                "states": ["extended", "extended", "extended", "extended", "extended"],
                "twoHands": False,
                "dx2": 0,
                "dy2": 0,
                "tipDist": 0,
            }
            for k in range(7)
        ],
    }
    seq_file.write_text(json.dumps(clip) + "\n{bad\n", encoding="utf-8")

    loaded = load_real_sequences(seq_file)
    assert len(loaded) == 1
    assert loaded[0][0] == "WAVE_HELLO"
    assert len(loaded[0][1]) == 7

    X_base, _ = build_sequence_dataset(seed=42)
    X_merged, _ = build_sequence_dataset(seed=42, sequence_dataset_path=seq_file)
    assert len(X_merged) == len(X_base) + 4
