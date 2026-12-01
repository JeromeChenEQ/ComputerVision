"""Turn 21 hand landmarks into a named gesture.

This is plain geometry, with no machine learning: check which fingers are
extended, then match that pattern against a small table. A few gestures
share a finger pattern and need one extra check:
  - thumbs up vs thumbs down: which way the thumb points
  - L shape vs point: the angle between thumb and index
  - OK vs pinch: whether the other three fingers are up

Gestures that involve movement (like 6-7) live in motion.py.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

# Landmark indices (see the diagram in hand_tracker.py).
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, PINKY_MCP = 9, 17

# (tip, PIP joint) for the four non-thumb fingers.
FINGERS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}

# --- Tuning knobs. All distances are fractions of hand size. ---------------

# Thumb tip to index tip distance below which they count as touching.
PINCH_THRESHOLD = 0.35

# In a fist the thumb also touches the index tip, so a pinch additionally
# needs the index tip held away from the palm (wrist to tip). A curled index
# sits at about 0.8; a pinching one is usually above 1.1.
PINCH_MIN_INDEX_REACH = 1.0

# How far the thumb tip must be above/below its base knuckle to count as
# thumbs up/down. If it's sideways (in between), it's neither.
THUMB_VERTICAL_MIN = 0.3

# Minimum angle in degrees between thumb and index for an L shape. Below
# this, the thumb is just loose beside a pointing finger.
L_MIN_ANGLE = 55.0


class Gesture(str, Enum):
    NONE = "none"
    FIST = "fist"
    OPEN_PALM = "open_palm"
    POINT = "point"
    PEACE = "peace"
    THREE = "three"
    FOUR = "four"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    L_SHAPE = "l_shape"
    PINKY_UP = "pinky_up"
    PINCH = "pinch"
    OK = "ok"
    SIX_SEVEN = "six_seven"  # two-hand movement, detected in motion.py


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    # Use only x and y. z (depth) from a single webcam is noisy.
    return float(np.linalg.norm(a[:2] - b[:2]))


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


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
    return _dist(lm[THUMB_TIP], lm[INDEX_TIP]) / hand_size(lm)


def thumb_index_angle(lm: np.ndarray) -> float:
    """Angle between the thumb direction and the index direction, in degrees."""
    thumb = lm[THUMB_TIP][:2] - lm[THUMB_MCP][:2]
    index = lm[INDEX_TIP][:2] - lm[INDEX_MCP][:2]
    return _angle_deg(thumb, index)


# Key order: thumb, index, middle, ring, pinky.
_PATTERNS: dict[tuple[bool, ...], Gesture] = {
    (False, False, False, False, False): Gesture.FIST,
    (True, True, True, True, True): Gesture.OPEN_PALM,
    (False, True, False, False, False): Gesture.POINT,
    (True, True, False, False, False): Gesture.L_SHAPE,    # or POINT, see classify
    (False, True, True, False, False): Gesture.PEACE,
    (False, True, True, True, False): Gesture.THREE,
    (False, True, True, True, True): Gesture.FOUR,
    (True, False, False, False, False): Gesture.THUMBS_UP,  # or DOWN, see classify
    (False, False, False, False, True): Gesture.PINKY_UP,
}


def classify(lm: np.ndarray) -> Gesture:
    f = fingers_extended(lm)

    # Thumb and index touching: OK or pinch. Check these first, because
    # while the fingers touch, the "is it extended?" test is unreliable.
    touching = pinch_ratio(lm) < PINCH_THRESHOLD
    if touching and f["middle"] and f["ring"] and f["pinky"]:
        return Gesture.OK
    index_reach = _dist(lm[INDEX_TIP], lm[WRIST]) / hand_size(lm)
    if touching and index_reach > PINCH_MIN_INDEX_REACH:
        return Gesture.PINCH

    key = (f["thumb"], f["index"], f["middle"], f["ring"], f["pinky"])
    gesture = _PATTERNS.get(key, Gesture.NONE)

    if gesture is Gesture.THUMBS_UP:
        # Image y grows downward: negative = thumb tip above its base.
        dy = (lm[THUMB_TIP][1] - lm[THUMB_MCP][1]) / hand_size(lm)
        if dy < -THUMB_VERTICAL_MIN:
            return Gesture.THUMBS_UP
        if dy > THUMB_VERTICAL_MIN:
            return Gesture.THUMBS_DOWN
        return Gesture.NONE  # thumb pointing sideways

    if gesture is Gesture.L_SHAPE and thumb_index_angle(lm) < L_MIN_ANGLE:
        return Gesture.POINT  # thumb is just loose, not spread out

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
