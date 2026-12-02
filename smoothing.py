"""Smoothing for jittery hand landmarks: the One Euro filter.

A plain moving average makes everything lag. The One Euro filter adapts:
when the hand is still it smooths heavily (no jitter), and when the hand
moves fast it barely smooths (no lag). See https://gery.casiez.net/1euro/

Tuning (coordinates are normalized 0-1, time in seconds):
  min_cutoff  lower = smoother when still, but more lag when starting to move
  beta        higher = less lag during fast movement, but more jitter
"""

from __future__ import annotations

import math

import numpy as np


def _alpha(dt: float, cutoff: np.ndarray | float) -> np.ndarray | float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.5, beta: float = 10.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t = 0.0

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        """Filter one new reading `x` (any shape) taken at time `t`."""
        if self._x is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self._t
        if dt <= 0:
            return self._x
        self._t = t

        # Estimate speed (smoothed), then pick the cutoff from it: faster
        # movement -> higher cutoff -> less smoothing.
        dx = (x - self._x) / dt
        a_d = _alpha(dt, self.d_cutoff)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        a = _alpha(dt, cutoff)
        self._x = a * x + (1 - a) * self._x
        return self._x
