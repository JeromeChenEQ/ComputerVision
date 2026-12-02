"""The one object type that the grab logic works with.

Real objects (found by YOLO) and virtual objects (drawn by us) are both
turned into a `SceneObject`, so grab.py doesn't care which one it's holding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from virtual import VirtualObject


@dataclass
class SceneObject:
    label: str                        # e.g. "cup", "ball", "star"
    box: np.ndarray                   # [x1, y1, x2, y2] in pixels
    source: Literal["real", "virtual"]
    confidence: float = 1.0           # YOLO's confidence; always 1.0 for virtual
    virtual: VirtualObject | None = None  # set for virtual objects, so grabbing can move them
    depth_cm: float | None = None     # distance from the camera; None if unknown

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])

    @property
    def size(self) -> float:
        return float(max(self.box[2] - self.box[0], self.box[3] - self.box[1]))

    def contains(self, point: np.ndarray, margin: float = 0.0) -> bool:
        """Is `point` inside the box, grown by `margin` pixels on every side?"""
        x, y = point
        x1, y1, x2, y2 = self.box
        return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin
