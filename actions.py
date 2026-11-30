"""What each gesture actually does.

No actions are mapped yet, so every confirmed gesture is just printed.
To add one, map (hand, gesture) to a function, for example:

    def say_hi() -> None:
        print("hi!")

    ACTIONS = {
        ("Right", Gesture.THUMBS_UP): say_hi,
        ("Left", Gesture.FIST): some_other_function,
    }

`hand` is "Left" or "Right", so the same gesture can do different things
on each hand.
"""

from __future__ import annotations

from typing import Callable

from gestures import Gesture

ACTIONS: dict[tuple[str, Gesture], Callable[[], None]] = {}


def run_action(hand: str, gesture: Gesture) -> None:
    fn = ACTIONS.get((hand, gesture))
    if fn is None:
        print(f"[{hand}] {gesture.value}")
        return
    print(f"[{hand}] {gesture.value} -> {fn.__name__}")
    fn()
