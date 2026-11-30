"""What each gesture actually does.

Edit ACTIONS to remap gestures. By default main.py runs in dry-run mode and
only prints. Pass --live to really change the system volume (macOS).
"""

from __future__ import annotations

import platform
import subprocess
from typing import Callable

from gestures import Gesture


def _osascript(script: str) -> None:
    if platform.system() != "Darwin":
        print("  (system actions are only implemented for macOS)")
        return
    subprocess.run(["osascript", "-e", script], check=False)


def volume_up() -> None:
    _osascript("set volume output volume ((output volume of (get volume settings)) + 10)")


def volume_down() -> None:
    _osascript("set volume output volume ((output volume of (get volume settings)) - 10)")


def toggle_mute() -> None:
    _osascript("set volume output muted (not (output muted of (get volume settings)))")


ACTIONS: dict[Gesture, tuple[str, Callable[[], None]]] = {
    Gesture.THUMBS_UP: ("volume up", volume_up),
    Gesture.PEACE: ("volume down", volume_down),
    Gesture.FIST: ("toggle mute", toggle_mute),
}


def run_action(gesture: Gesture, live: bool = False) -> None:
    entry = ACTIONS.get(gesture)
    if entry is None:
        print(f"[gesture] {gesture.value}")
        return
    label, fn = entry
    print(f"[gesture] {gesture.value} -> {label}{'' if live else ' (dry run)'}")
    if live:
        fn()
