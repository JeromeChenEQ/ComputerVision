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

Depth: when both the hand's and the object's distance are known, a grab
also needs the hand to be at the object's depth (within DEPTH_TOLERANCE), so
a hand merely in front of an object doesn't grab it. If the depth of either
is unknown, it falls back to the 2D check. A held virtual object follows
your hand toward and away from the camera too.

Closing and opening use two different thresholds (hysteresis): the hand must
close past one value to grab, and open past a higher one to release. Between
them nothing changes, so a hand hovering near a single threshold doesn't
flicker between grabbed and released.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from gestures import PINCH_THRESHOLD, hand_size, pinch_ratio
from hand_tracker import Hand
from objects import SceneObject

PALM = [0, 5, 9, 13, 17]           # wrist + the four knuckles
FINGERTIPS = [4, 8, 12, 16, 20]

# Grab tolerance: the grab point may be this far outside an object's box
# (as a fraction of the object's size).
GRAB_MARGIN = 0.15

# Frames the grip must stay closed / open before we grab / release.
# Stops a single flickery frame from dropping the object.
GRIP_FRAMES = 3


def depth_tolerance(depth_cm: float) -> float:
    """How far (cm) the hand may be in front of / behind an object and still
    grab it. Grows with distance, because depth estimates get less precise."""
    return max(8.0, 0.15 * depth_cm)


def depth_gap(hand_cm: float | None, obj: SceneObject) -> float | None:
    """Hand distance minus object distance (positive = hand is behind the
    object, i.e. farther from the camera). None if either is unknown."""
    if hand_cm is None or obj.depth_cm is None:
        return None
    return hand_cm - obj.depth_cm

GRIP_CALIBRATION_PATH = Path(__file__).parent / "models" / "grip_calibration.json"


@dataclass
class GripThresholds:
    """Grip amount = average fingertip distance from the palm center, as a
    fraction of hand size. Open hand is about 1.0, fist about 0.3. The HUD
    shows the live value, so you can see where yours sit."""
    close_below: float = 0.6   # hand counts as closed once below this ...
    open_above: float = 0.8    # ... and open again only once above this
    pinch_close_below: float = PINCH_THRESHOLD
    pinch_open_above: float = PINCH_THRESHOLD + 0.15

    @classmethod
    def load(cls, path: Path = GRIP_CALIBRATION_PATH) -> "GripThresholds":
        """Defaults, overridden by the calibration that training the
        learned gestures writes (see learned_gestures.py), if present."""
        t = cls()
        if path.exists():
            data = json.loads(path.read_text())
            t.close_below = data.get("close_below", t.close_below)
            t.open_above = data.get("open_above", t.open_above)
        return t


def palm_center(lm: np.ndarray) -> np.ndarray:
    return lm[PALM, :2].mean(axis=0)


def grip_amount(lm: np.ndarray) -> float:
    """How open the hand is: average fingertip distance from the palm center.
    Small = closed."""
    tips = lm[FINGERTIPS, :2]
    return float(np.linalg.norm(tips - palm_center(lm), axis=1).mean() / hand_size(lm))


def is_closed(lm: np.ndarray, was_closed: bool, t: GripThresholds) -> bool:
    """Gripping (fist or pinch), with hysteresis: a hand that was closed
    stays closed until it clearly opens."""
    grip, pinch = grip_amount(lm), pinch_ratio(lm)
    if was_closed:
        return grip < t.open_above or pinch < t.pinch_open_above
    return grip < t.close_below or pinch < t.pinch_close_below


def grip_mode(lm: np.ndarray, t: GripThresholds) -> str:
    """"pinch" for a thumb+index pinch with the hand otherwise open, else "palm".
    (In a fist the thumb also rests on the index finger, so a fist would look
    like a pinch too; that's why a fist is checked first.)"""
    if grip_amount(lm) >= t.close_below and pinch_ratio(lm) < t.pinch_close_below:
        return "pinch"
    return "palm"


def grab_point(hand: Hand, mode: str, width: int, height: int) -> np.ndarray:
    """Where the hand 'holds' things, in pixels: between thumb and index tip
    for a pinch, the palm center otherwise."""
    lm = hand.landmarks
    pt = (lm[4, :2] + lm[8, :2]) / 2 if mode == "pinch" else palm_center(lm)
    return pt * np.array([width, height])


class HandGrabber:
    def __init__(self, label: str, thresholds: GripThresholds | None = None):
        self.label = label             # "Left" / "Right"
        self.thresholds = thresholds or GripThresholds.load()
        self.held: SceneObject | None = None
        self.point: np.ndarray | None = None  # current grab point, for drawing
        self.gripping = False
        self._closed_now = False       # this frame's raw grip state (with hysteresis)
        self._offset = np.zeros(2)     # object center minus grab point, at grab time
        self._mode = "palm"            # grab point type, locked while holding
        self._closed_frames = 0
        self._open_frames = 0
        self.hand_cm: float | None = None  # this hand's distance from the camera
        self._grab_hand_cm: float | None = None
        self._depth_offset = 0.0       # object depth minus hand depth, at grab time
        # An object the hand is over in 2D but at the wrong depth to grab,
        # and by how much (see depth_gap). For on-screen hints.
        self.hint: tuple[SceneObject, float] | None = None

    def update(self, hand: Hand | None, objects: list[SceneObject],
               frame_shape: tuple[int, ...],
               hand_cm: float | None = None) -> list[tuple[str, SceneObject]]:
        self.hand_cm = hand_cm
        self.hint = None
        if hand is None:  # hand left the view: drop whatever it held
            self.point, self.gripping, self._closed_now = None, False, False
            self._closed_frames = self._open_frames = 0
            return self.release()

        h, w = frame_shape[:2]
        # Lock the grab point type while holding. If it switched between
        # "pinch" and "palm" mid-hold, the object would jump.
        if self.held is None:
            self._mode = grip_mode(hand.landmarks, self.thresholds)
        self.point = grab_point(hand, self._mode, w, h)
        closed = is_closed(hand.landmarks, self._closed_now, self.thresholds)
        self._closed_now = closed
        self._closed_frames = self._closed_frames + 1 if closed else 0
        self._open_frames = 0 if closed else self._open_frames + 1
        if self._closed_frames >= GRIP_FRAMES:
            self.gripping = True
        elif self._open_frames >= GRIP_FRAMES:
            self.gripping = False

        if self.held is None:
            # Only grab at the moment the grip closes. Otherwise a closed
            # fist sweeping across the screen would grab whatever it touches.
            target = self._pick(objects)
            if self._closed_frames == GRIP_FRAMES and target is not None:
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
        """The object this hand would grab right now, or None. Also sets
        self.hint when the hand is over an object but at the wrong depth."""
        under_hand = [
            o for o in objects
            if o.contains(self.point, GRAB_MARGIN * o.size)
            and (o.virtual is None or o.virtual.held_by is None)  # not in the other hand
        ]
        if not under_hand:
            return None

        def reachable(o: SceneObject) -> bool:
            gap = depth_gap(self.hand_cm, o)
            return gap is None or abs(gap) <= depth_tolerance(o.depth_cm)

        candidates = [o for o in under_hand if reachable(o)]
        if not candidates:
            nearest = min(under_hand, key=lambda o: np.linalg.norm(o.center - self.point))
            self.hint = (nearest, depth_gap(self.hand_cm, nearest))
            return None
        # Prefer the object nearest in depth (if known), then virtual over
        # real (virtual is drawn on top), then the closest center.
        return min(candidates, key=lambda o: (
            abs(depth_gap(self.hand_cm, o) or 0.0),
            o.source != "virtual",
            np.linalg.norm(o.center - self.point)))

    def _grab(self, obj: SceneObject) -> list[tuple[str, SceneObject]]:
        self.held = obj
        self._offset = obj.center - self.point
        self._grab_hand_cm = self.hand_cm
        if obj.virtual is not None:
            obj.virtual.held_by = self.label
            if self.hand_cm is not None:
                self._depth_offset = obj.virtual.depth_cm - self.hand_cm
        return [("grab", obj)]

    def _follow(self, objects: list[SceneObject]) -> None:
        offset = self._offset
        if self._grab_hand_cm and self.hand_cm:
            # Seen from closer up, the gap between hand and object looks bigger.
            offset = offset * (self._grab_hand_cm / self.hand_cm)
        expected = self.point + offset  # where the object's center should be now
        if self.held.virtual is not None:
            virtual = self.held.virtual
            virtual.center = expected.astype(np.float32)
            if self.hand_cm is not None and self._grab_hand_cm is not None:
                virtual.set_depth(self.hand_cm + self._depth_offset)
            self.held = virtual.to_scene_object()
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
