"""What gestures and grabs actually do.

Nothing is mapped yet, so every event is just printed.

GESTURES: map (hand, gesture) to a function with no arguments:

    def say_hi() -> None:
        print("hi!")

    ACTIONS = {
        ("Right", Gesture.THUMBS_UP): say_hi,
        ("Left", Gesture.FIST): some_other_function,
    }

`hand` is "Left" or "Right", so the same gesture can do different things
on each hand. Two-hand gestures (currently only Gesture.SIX_SEVEN) use
"Both":

    ("Both", Gesture.SIX_SEVEN): some_function,

GRABS: map (hand, event, label) to a function that receives the object.
`event` is "grab" or "release"; `label` is the object's name, e.g. "ball",
"cube", a PNG's file name, or a YOLO label like "cup". Use "*" as the label
to match any object:

    def on_grab(obj: SceneObject) -> None:
        print(f"got the {obj.label} ({obj.source})")

    OBJECT_ACTIONS = {
        ("Right", "grab", "cup"): on_grab,
        ("Left", "release", "*"): on_grab,
    }
"""

from __future__ import annotations

from typing import Callable

from gestures import Gesture
from objects import SceneObject

ACTIONS: dict[tuple[str, Gesture], Callable[[], None]] = {}

OBJECT_ACTIONS: dict[tuple[str, str, str], Callable[[SceneObject], None]] = {}


def run_action(hand: str, gesture: Gesture) -> None:
    fn = ACTIONS.get((hand, gesture))
    if fn is None:
        print(f"[{hand}] {gesture.value}")
        return
    print(f"[{hand}] {gesture.value} -> {fn.__name__}")
    fn()


def run_object_event(hand: str, event: str, obj: SceneObject) -> None:
    fn = OBJECT_ACTIONS.get((hand, event, obj.label)) or OBJECT_ACTIONS.get((hand, event, "*"))
    text = f"[{hand}] {event} {obj.label} ({obj.source})"
    if fn is None:
        print(text)
        return
    print(f"{text} -> {fn.__name__}")
    fn(obj)
