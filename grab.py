"""Grabbing real and virtual objects with your hands.

One `HandGrabber` per hand. Each frame it:
  1. Checks whether the hand is gripping (fist-like, or thumb+index pinch).
  2. At the moment the grip closes, grabs the object under the grab point.
  3. While gripping, keeps holding it:
       virtual: moves the object along with your hand
       real:    follows the matching YOLO box. If your hand hides the object
                and YOLO loses it, keeps the last box and moves it with your hand.
  4. When the grip opens (or the hand leaves the view), releases it.

It returns ("grab", obj) and ("release", obj) events for main.py.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from gestures import PINCH_THRESHOLD, hand_size, pinch_ratio
from hand_tracker import Hand
from objects import SceneObject

PALM = [0, 5, 9, 13, 17]           # wrist + the four knuckles
FINGERTIPS = [4, 8, 12, 16, 20]

# Average fingertip distance from the palm center (as a fraction of hand
# size) below which the hand counts as gripping. Open hand is about 1.0,
# fist about 0.3.
GRIP_CLOSED_MAX = 0.7

# Grab tolerance: the grab point may be this far outside an object's box
# (as a fraction of the object's size).
GRAB_MARGIN = 0.15

# Frames the grip must stay closed / open before we grab / release.
# Stops a single flickery frame from dropping the object.
GRIP_FRAMES = 3


def palm_center(lm: np.ndarray) -> np.ndarray:
    return lm[PALM, :2].mean(axis=0)


def grip_amount(lm: np.ndarray) -> float:
    """How open the hand is: average fingertip distance from the palm center.
    Small = closed."""
    tips = lm[FINGERTIPS, :2]
    return float(np.linalg.norm(tips - palm_center(lm), axis=1).mean() / hand_size(lm))


def is_pinching(lm: np.ndarray) -> bool:
    return pinch_ratio(lm) < PINCH_THRESHOLD


def is_gripping(lm: np.ndarray) -> bool:
    return grip_amount(lm) < GRIP_CLOSED_MAX or is_pinching(lm)


def grip_mode(lm: np.ndarray) -> str:
    """"pinch" for a thumb+index pinch with the hand otherwise open, else "palm".
    (In a fist the thumb also rests on the index finger, so a fist would look
    like a pinch too; that's why a fist is checked first.)"""
    if grip_amount(lm) >= GRIP_CLOSED_MAX and is_pinching(lm):
        return "pinch"
    return "palm"


def grab_point(hand: Hand, mode: str, width: int, height: int) -> np.ndarray:
    """Where the hand 'holds' things, in pixels: between thumb and index tip
    for a pinch, the palm center otherwise."""
    lm = hand.landmarks
    pt = (lm[4, :2] + lm[8, :2]) / 2 if mode == "pinch" else palm_center(lm)
    return pt * np.array([width, height])


class HandGrabber:
    def __init__(self, label: str):
        self.label = label             # "Left" / "Right"
        self.held: SceneObject | None = None
        self.point: np.ndarray | None = None  # current grab point, for drawing
        self.gripping = False
        self._offset = np.zeros(2)     # object center minus grab point, at grab time
        self._mode = "palm"            # grab point type, locked while holding
        self._closed_frames = 0
        self._open_frames = 0

    def update(self, hand: Hand | None, objects: list[SceneObject],
               frame_shape: tuple[int, ...]) -> list[tuple[str, SceneObject]]:
        if hand is None:  # hand left the view: drop whatever it held
            self.point, self.gripping = None, False
            self._closed_frames = self._open_frames = 0
            return self.release()

        h, w = frame_shape[:2]
        # Lock the grab point type while holding. If it switched between
        # "pinch" and "palm" mid-hold, the object would jump.
        if self.held is None:
            self._mode = grip_mode(hand.landmarks)
        self.point = grab_point(hand, self._mode, w, h)
        closed = is_gripping(hand.landmarks)
        self._closed_frames = self._closed_frames + 1 if closed else 0
        self._open_frames = 0 if closed else self._open_frames + 1
        if self._closed_frames >= GRIP_FRAMES:
            self.gripping = True
        elif self._open_frames >= GRIP_FRAMES:
            self.gripping = False

        if self.held is None:
            # Only grab at the moment the grip closes. Otherwise a closed
            # fist sweeping across the screen would grab whatever it touches.
            if self._closed_frames == GRIP_FRAMES:
                target = self._pick(objects)
                if target is not None:
                    return self._grab(target)
            return []

        if not self.gripping:
            return self.release()
        # While the hand is opening (but release isn't confirmed yet), the
        # grab point is unreliable, so hold the object still instead.
        if closed:
            self._follow(objects)
        return []

    def release(self) -> list[tuple[str, SceneObject]]:
        if self.held is None:
            return []
        obj, self.held = self.held, None
        if obj.virtual is not None:
            obj.virtual.held_by = None
        return [("release", obj)]

    def _pick(self, objects: list[SceneObject]) -> SceneObject | None:
        candidates = [
            o for o in objects
            if o.contains(self.point, GRAB_MARGIN * o.size)
            and (o.virtual is None or o.virtual.held_by is None)  # not in the other hand
        ]
        if not candidates:
            return None
        # Prefer virtual objects (drawn on top), then the closest center.
        return min(candidates, key=lambda o: (o.source != "virtual",
                                              np.linalg.norm(o.center - self.point)))

    def _grab(self, obj: SceneObject) -> list[tuple[str, SceneObject]]:
        self.held = obj
        self._offset = obj.center - self.point
        if obj.virtual is not None:
            obj.virtual.held_by = self.label
        return [("grab", obj)]

    def _follow(self, objects: list[SceneObject]) -> None:
        expected = self.point + self._offset  # where the object's center should be now
        if self.held.virtual is not None:
            self.held.virtual.center = expected.astype(np.float32)
            self.held = self.held.virtual.to_scene_object()
            return

        # Real object: look for the same kind of object near where we expect it.
        nearby = [o for o in objects if o.source == "real" and o.label == self.held.label
                  and np.linalg.norm(o.center - expected) < self.held.size]
        if nearby:
            self.held = min(nearby, key=lambda o: np.linalg.norm(o.center - expected))
        else:
            # YOLO lost it (probably hidden by your hand): carry the old box along.
            shift = expected - self.held.center
            self.held = replace(self.held, box=self.held.box + np.tile(shift, 2).astype(np.float32))
