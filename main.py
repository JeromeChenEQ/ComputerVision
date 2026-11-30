"""Webcam gesture control: the main loop.

    python main.py

Tracks both hands. Each hand gets its own gesture and debouncer, so the left
and right hands can trigger different actions (see actions.py).
Press q or Esc in the video window to quit.
"""

from __future__ import annotations

import argparse
import time

import cv2

from actions import run_action
from gestures import Gesture, GestureStabilizer, classify, pinch_ratio
from hand_tracker import HAND_CONNECTIONS, Hand, HandTracker

HAND_LABELS = ("Left", "Right")
HUD_COLORS = {"Left": (255, 180, 0), "Right": (0, 180, 255)}  # BGR


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hand gesture control with MediaPipe")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    return p.parse_args()


def draw_hand(frame, hand: Hand) -> None:
    h, w = frame.shape[:2]
    pts = [hand.pixel(i, w, h) for i in range(21)]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
    for i, pt in enumerate(pts):
        color = (0, 0, 255) if i in (4, 8, 12, 16, 20) else (0, 200, 0)  # tips red
        cv2.circle(frame, pt, 5, color, -1)
    cv2.putText(frame, hand.handedness, (pts[0][0] - 20, pts[0][1] + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, HUD_COLORS[hand.handedness], 2)


def draw_hud(frame, per_hand: dict[str, dict], fps: float) -> None:
    cv2.putText(frame, f"fps: {fps:.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    for row, label in enumerate(HAND_LABELS):
        info = per_hand[label]
        pinch = f"  pinch {info['pinch']:.2f}" if info["pinch"] is not None else ""
        text = f"{label}: {info['raw'].value} / {info['confirmed'].value}{pinch}"
        cv2.putText(frame, text, (10, 60 + row * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, HUD_COLORS[label], 2)


def hands_by_label(hands: list[Hand]) -> dict[str, Hand]:
    """{"Left": hand, "Right": hand}. If the model labels both hands the same
    (it occasionally does), keep the more confident one."""
    out: dict[str, Hand] = {}
    for hand in hands:
        current = out.get(hand.handedness)
        if current is None or hand.score > current.score:
            out[hand.handedness] = hand
    return out


def main() -> None:
    args = parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            "Could not open the webcam. On macOS, allow camera access for your "
            "terminal / VS Code in System Settings > Privacy & Security > Camera."
        )

    # One debouncer per hand, so a left-hand gesture doesn't reset the right's.
    stabilizers = {label: GestureStabilizer(hold_frames=6) for label in HAND_LABELS}
    prev_time = time.perf_counter()
    fps = 0.0

    with HandTracker(max_hands=2) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Mirror the image so it acts like a mirror. MediaPipe's
            # Left/Right labels assume mirrored input, so do this BEFORE
            # detection.
            frame = cv2.flip(frame, 1)

            hands = tracker.process(frame)
            for hand in hands:
                draw_hand(frame, hand)

            found = hands_by_label(hands)
            per_hand = {}
            for label in HAND_LABELS:
                hand = found.get(label)
                # A hand that's out of view counts as NONE, which also resets
                # its debouncer.
                raw = classify(hand.landmarks) if hand else Gesture.NONE
                pinch = pinch_ratio(hand.landmarks) if hand else None

                confirmed = stabilizers[label].update(raw)
                if confirmed is not None and confirmed is not Gesture.NONE:
                    run_action(label, confirmed)

                per_hand[label] = {"raw": raw, "confirmed": stabilizers[label].current,
                                   "pinch": pinch}

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))  # smoothed
            prev_time = now

            draw_hud(frame, per_hand, fps)
            cv2.imshow("Gesture Control", frame)

            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):  # q or Esc
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
