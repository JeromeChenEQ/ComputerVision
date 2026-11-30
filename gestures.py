"""Turn 21 hand landmarks into a named gesture.

This is plain geometry, with no machine learning: check which fingers are
extended, then match that pattern against a small table. It's easy to
understand and tweak. Once you outgrow it, you can train a small classifier
on recorded landmarks instead.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

# Landmark indices (see the diagram in hand_tracker.py).
WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 5, 9, 17

# (tip, PIP joint) for the four non-thumb fingers.
FINGERS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}

# Thumb tip to index tip distance, as a fraction of hand size, below which
# we call it a pinch. Tune this for your camera and hand.
PINCH_THRESHOLD = 0.35

# In a fist the thumb also touches the index tip, so a pinch additionally
# needs the index tip held away from the palm (wrist to tip distance, as a
# fraction of hand size). A curled index sits at about 0.8; a pinching one is
# usually above 1.1.
PINCH_MIN_INDEX_REACH = 1.0


class Gesture(str, Enum):
    NONE = "none"
    FIST = "fist"
    OPEN_PALM = "open_palm"
    POINT = "point"
    PEACE = "peace"
    THUMBS_UP = "thumbs_up"
    PINCH = "pinch"


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    # Use only x and y. z (depth) from a single webcam is noisy.
    return float(np.linalg.norm(a[:2] - b[:2]))


def hand_size(lm: np.ndarray) -> float:
    """Wrist to middle-finger knuckle. Used to make distances scale-free,
    so gestures work whether your hand is near or far from the camera."""
    return _dist(lm[WRIST], lm[MIDDLE_MCP]) or 1e-6


def fingers_extended(lm: np.ndarray) -> dict[str, bool]:
    """Which fingers are straight?

    A finger counts as extended if its tip is farther from the wrist than its
    middle joint is. This works no matter how the hand is rotated, unlike
    a simple "tip.y < joint.y" check.
    """
    wrist = lm[WRIST]
    state = {
        name: _dist(lm[tip], wrist) > _dist(lm[pip], wrist)
        for name, (tip, pip) in FINGERS.items()
    }
    # The thumb bends sideways, so compare against the pinky knuckle instead:
    # a folded thumb tucks its tip across the palm toward the pinky.
    state["thumb"] = _dist(lm[THUMB_TIP], lm[PINKY_MCP]) > _dist(lm[THUMB_IP], lm[PINKY_MCP])
    return state


def pinch_ratio(lm: np.ndarray) -> float:
    """Thumb tip to index tip distance, as a fraction of hand size.
    About 0.1 when touching, above 1.0 when wide open. Handy as a slider."""
    return _dist(lm[THUMB_TIP], lm[8]) / hand_size(lm)


# Order: thumb, index, middle, ring, pinky.
_PATTERNS: dict[tuple[bool, ...], Gesture] = {
    (False, False, False, False, False): Gesture.FIST,
    (True, True, True, True, True): Gesture.OPEN_PALM,
    (False, True, False, False, False): Gesture.POINT,
    (True, True, False, False, False): Gesture.POINT,  # thumb is often loose
    (False, True, True, False, False): Gesture.PEACE,
    (True, False, False, False, False): Gesture.THUMBS_UP,
}


def classify(lm: np.ndarray) -> Gesture:
    # Check pinch first: during a pinch the finger states are ambiguous.
    index_reach = _dist(lm[8], lm[WRIST]) / hand_size(lm)
    if pinch_ratio(lm) < PINCH_THRESHOLD and index_reach > PINCH_MIN_INDEX_REACH:
        return Gesture.PINCH

    f = fingers_extended(lm)
    key = (f["thumb"], f["index"], f["middle"], f["ring"], f["pinky"])
    gesture = _PATTERNS.get(key, Gesture.NONE)

    # Image y grows downward, so "up" means the thumb tip is above the wrist.
    if gesture is Gesture.THUMBS_UP and lm[THUMB_TIP][1] > lm[WRIST][1]:
        return Gesture.NONE
    return gesture


class GestureStabilizer:
    """Debounce noisy per-frame predictions.

    The classifier flickers for a frame or two during transitions. This only
    reports a gesture after it has been seen `hold_frames` frames in a row,
    and reports it once (on change) instead of every frame.
    """

    def __init__(self, hold_frames: int = 6):
        self.hold_frames = hold_frames
        self.current = Gesture.NONE  # last confirmed gesture
        self._candidate = Gesture.NONE
        self._count = 0

    def update(self, gesture: Gesture) -> Gesture | None:
        """Feed one frame's prediction. Returns a gesture only on the frame
        it becomes confirmed, otherwise None."""
        if gesture == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = gesture, 1

        if self._count >= self.hold_frames and self._candidate != self.current:
            self.current = self._candidate
            return self.current
        return None
