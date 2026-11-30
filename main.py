"""Webcam gesture control: the main loop.

    python main.py            # dry run: shows gestures, prints actions
    python main.py --live     # actually run the actions (macOS volume)

Press q or Esc in the video window to quit.
"""

from __future__ import annotations

import argparse
import time

import cv2

from actions import run_action
from gestures import Gesture, GestureStabilizer, classify, pinch_ratio
from hand_tracker import HAND_CONNECTIONS, Hand, HandTracker


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hand gesture control with MediaPipe")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--max-hands", type=int, default=1)
    p.add_argument("--live", action="store_true", help="run real actions, not just print")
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
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)


def draw_hud(frame, gesture: Gesture, confirmed: Gesture, fps: float,
             pinch: float | None, live: bool) -> None:
    lines = [
        f"raw: {gesture.value}",
        f"confirmed: {confirmed.value}",
        f"fps: {fps:.0f}",
        "mode: LIVE" if live else "mode: dry run",
    ]
    if pinch is not None:
        lines.append(f"pinch: {pinch:.2f}")
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def main() -> None:
    args = parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            "Could not open the webcam. On macOS, allow camera access for your "
            "terminal / VS Code in System Settings > Privacy & Security > Camera."
        )

    stabilizer = GestureStabilizer(hold_frames=6)
    prev_time = time.perf_counter()
    fps = 0.0

    with HandTracker(max_hands=args.max_hands) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Mirror the image so it acts like a mirror. MediaPipe's
            # Left/Right labels assume mirrored input, so do this BEFORE
            # detection.
            frame = cv2.flip(frame, 1)

            hands = tracker.process(frame)

            gesture, pinch = Gesture.NONE, None
            for hand in hands:
                draw_hand(frame, hand)
            if hands:
                # Boilerplate: gestures come from the first hand only.
                lm = hands[0].landmarks
                gesture = classify(lm)
                pinch = pinch_ratio(lm)

            confirmed = stabilizer.update(gesture)
            if confirmed is not None and confirmed is not Gesture.NONE:
                run_action(confirmed, live=args.live)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))  # smoothed
            prev_time = now

            draw_hud(frame, gesture, stabilizer.current, fps, pinch, args.live)
            cv2.imshow("Gesture Control", frame)

            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):  # q or Esc
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
