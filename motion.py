"""Gestures made of movement over time, not a single hand shape."""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from gestures import WRIST, hand_size
from hand_tracker import Hand


class SixSevenDetector:
    """The "6-7" gesture: both hands held out and bobbing up and down in
    opposite directions (one goes up while the other goes down).

    How it works: keep the last `window_s` seconds of each wrist's height.
    When the hands move in opposite directions, the difference between
    their heights swings back and forth. When they move together, it stays
    flat. So we count how many times that difference swings from clearly
    above its average to clearly below it (a "flip").

    Tuning knobs (distances are fractions of hand size):
      min_swing   how far each hand must travel up/down within the window
      min_flips   how many back-and-forth swings are needed (3 = 1.5 bobs)
      cooldown_s  quiet time after firing, so one bout doesn't fire twice
    """

    def __init__(self, window_s: float = 1.5, min_swing: float = 0.3,
                 min_flips: int = 3, cooldown_s: float = 1.5):
        self.window_s = window_s
        self.min_swing = min_swing
        self.min_flips = min_flips
        self.cooldown_s = cooldown_s
        self._history: deque[tuple[float, float, float, float]] = deque()  # t, left y, right y, size
        self._last_fire = -math.inf

    def update(self, left: Hand | None, right: Hand | None,
               now: float | None = None) -> bool:
        """Feed one frame. Returns True on the frame the gesture is detected."""
        now = time.monotonic() if now is None else now

        if left is None or right is None:  # needs both hands in view
            self._history.clear()
            return False

        size = (hand_size(left.landmarks) + hand_size(right.landmarks)) / 2
        self._history.append((now, left.landmarks[WRIST][1], right.landmarks[WRIST][1], size))
        while now - self._history[0][0] > self.window_s:
            self._history.popleft()

        if now - self._last_fire < self.cooldown_s or len(self._history) < 5:
            return False

        h = np.array([row[1:] for row in self._history])
        scale = h[:, 2].mean()  # average hand size over the window
        left_y, right_y = h[:, 0] / scale, h[:, 1] / scale

        # Both hands must really move; one hand bobbing alone doesn't count.
        if np.ptp(left_y) < self.min_swing or np.ptp(right_y) < self.min_swing:
            return False

        diff = left_y - right_y
        diff -= diff.mean()  # hands can be at different heights; only the swing matters
        if self._count_flips(diff, self.min_swing / 2) >= self.min_flips:
            self._last_fire = now
            self._history.clear()
            return True
        return False

    @staticmethod
    def _count_flips(values: np.ndarray, threshold: float) -> int:
        """Count swings between > +threshold and < -threshold. Values in
        between are ignored, so small jitter doesn't count."""
        flips, side = 0, 0
        for v in values:
            s = 1 if v > threshold else -1 if v < -threshold else 0
            if s and s != side:
                if side:
                    flips += 1
                side = s
        return flips
