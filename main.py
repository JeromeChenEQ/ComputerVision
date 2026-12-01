"""Webcam gesture control + AR objects: the main loop.

    python main.py                # everything on
    python main.py --no-yolo      # start without real-object detection

Tracks both hands. Each hand gets its own gesture and debouncer, so the left
and right hands can trigger different actions (see actions.py). Virtual
objects are drawn on the video; close your hand on one to grab it and move
it around. Real objects found by YOLO can be grabbed too (they just don't
move, since they're real).

Keys (in the video window):
    b / c / i  add a ball / cube / image (PNGs from assets/)
    r          reset the virtual objects
    y          turn YOLO real-object detection on/off
    s          swap which hand is called Left / Right
    q / Esc    quit

Each frame:
    camera ─► mirror ─► hands (MediaPipe) ─┬─► gestures ─────────► actions
                     └► real objects (YOLO)─┼─► grabs ────────────► actions
                        virtual objects ────┘
    then draw: virtual objects, YOLO boxes, hands, HUD
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import cv2

from actions import run_action, run_object_event
from detector import YoloDetector
from gestures import Gesture, GestureStabilizer, classify, pinch_ratio
from grab import HandGrabber
from hand_tracker import HAND_CONNECTIONS, Hand, HandTracker
from motion import SixSevenDetector
from objects import SceneObject
from virtual import VirtualScene

HAND_LABELS = ("Left", "Right")
HUD_COLORS = {"Left": (255, 180, 0), "Right": (0, 180, 255)}  # BGR
REAL_BOX_COLOR = (200, 200, 200)
KEY_HELP = "b/c/i add  r reset  y yolo  s swap  q quit"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hand gesture control + AR objects")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--swap-hands", action="store_true",
                   help="start with Left/Right swapped (toggle any time with 's')")
    p.add_argument("--no-yolo", action="store_true",
                   help="start with YOLO off (toggle any time with 'y')")
    p.add_argument("--yolo-model", default="models/yolo11n.pt",
                   help="YOLO weights; downloaded automatically if missing")
    p.add_argument("--yolo-conf", type=float, default=0.4,
                   help="minimum YOLO confidence to show a detection (0-1)")
    p.add_argument("--yolo-every", type=int, default=2,
                   help="run YOLO every N frames (higher = smoother video, laggier boxes)")
    return p.parse_args()


def apply_swap(hands: list[Hand], swap: bool) -> list[Hand]:
    """Flip every hand's Left/Right label when `swap` is on."""
    if not swap:
        return hands
    other = {"Left": "Right", "Right": "Left"}
    return [dataclasses.replace(h, handedness=other[h.handedness]) for h in hands]


def hands_by_label(hands: list[Hand]) -> dict[str, Hand]:
    """{"Left": hand, "Right": hand}. If the model labels both hands the same
    (it occasionally does), keep the more confident one."""
    out: dict[str, Hand] = {}
    for hand in hands:
        current = out.get(hand.handedness)
        if current is None or hand.score > current.score:
            out[hand.handedness] = hand
    return out


# --- Drawing -----------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(frame, text: str, org, scale: float, color, thickness: int = 2) -> None:
    """Text with a black outline, so it's readable on any background."""
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_hand(frame, hand: Hand) -> None:
    h, w = frame.shape[:2]
    pts = [hand.pixel(i, w, h) for i in range(21)]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
    for i, pt in enumerate(pts):
        color = (0, 0, 255) if i in (4, 8, 12, 16, 20) else (0, 200, 0)  # tips red
        cv2.circle(frame, pt, 5, color, -1)
    put_text(frame, hand.handedness, (pts[0][0] - 20, pts[0][1] + 25),
             0.6, HUD_COLORS[hand.handedness])


def draw_box(frame, obj: SceneObject, color, thickness: int, text: str) -> None:
    """Box with its label on a solid tag above it (inside it if at the top edge)."""
    x1, y1, x2, y2 = (int(v) for v in obj.box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    (tw, th), base = cv2.getTextSize(text, FONT, 0.55, 1)
    ty = y1 - 4 if y1 - th - base - 4 > 0 else y1 + th + 4
    cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + base), color, -1)
    cv2.putText(frame, text, (x1 + 3, ty), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def draw_objects(frame, real: list[SceneObject], grabbers: dict[str, HandGrabber]) -> None:
    for obj in real:
        draw_box(frame, obj, REAL_BOX_COLOR, 1, f"{obj.label} {obj.confidence:.2f}")
    # Whatever each hand is holding gets a thick box in that hand's color.
    for label, g in grabbers.items():
        if g.held is not None:
            draw_box(frame, g.held, HUD_COLORS[label], 3, f"{label}: {g.held.label}")


def draw_grab_points(frame, grabbers: dict[str, HandGrabber]) -> None:
    """A ring where each hand would grab; filled while the hand is gripping."""
    for label, g in grabbers.items():
        if g.point is not None:
            center = tuple(int(v) for v in g.point)
            cv2.circle(frame, center, 12, HUD_COLORS[label], -1 if g.gripping else 2)


def draw_hud(frame, per_hand: dict[str, dict], fps: float, swap: bool,
             yolo_on: bool, both_text: str | None) -> None:
    status = (f"fps: {fps:.0f}   hands: {'SWAPPED' if swap else 'normal'}   "
              f"yolo: {'on' if yolo_on else 'off'}")
    put_text(frame, status, (10, 30), 0.7, (0, 255, 255))
    for row, label in enumerate(HAND_LABELS):
        info = per_hand[label]
        pinch = f"  pinch {info['pinch']:.2f}" if info["pinch"] is not None else ""
        text = f"{label}: {info['raw'].value} / {info['confirmed'].value}{pinch}"
        put_text(frame, text, (10, 60 + row * 28), 0.7, HUD_COLORS[label])
    if both_text:
        put_text(frame, f"Both: {both_text}", (10, 60 + len(HAND_LABELS) * 28), 0.9, (0, 255, 0))
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 30), (frame.shape[1], h), (0, 0, 0), -1)
    cv2.putText(frame, KEY_HELP, (10, h - 10), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


# --- Main loop -----------------------------------------------------------------

def main() -> None:
    args = parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            "Could not open the webcam. On macOS, allow camera access for your "
            "terminal / VS Code in System Settings > Privacy & Security > Camera."
        )

    print("Loading YOLO ...")
    detector = YoloDetector(args.yolo_model, confidence=args.yolo_conf,
                            every_n_frames=args.yolo_every)
    yolo_on = not args.no_yolo
    scene = VirtualScene()
    scene_ready = False  # laid out on the first frame, once we know its size

    # One debouncer and one grabber per hand, so the hands don't interfere.
    stabilizers = {label: GestureStabilizer(hold_frames=6) for label in HAND_LABELS}
    grabbers = {label: HandGrabber(label) for label in HAND_LABELS}
    swap = args.swap_hands
    six_seven = SixSevenDetector()
    show_both_until = 0.0  # keep "Both: six_seven" on screen briefly after it fires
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
            if not scene_ready:
                scene.reset(frame.shape[1], frame.shape[0])
                scene_ready = True

            # 1. Look at the clean camera image, before anything is drawn on it,
            #    so YOLO only ever sees the real world.
            hands = apply_swap(tracker.process(frame), swap)
            found = hands_by_label(hands)
            real = detector.detect(frame) if yolo_on else []

            # 2. Per-hand gestures.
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

            # 3. Two-hand movement gestures. Left/right order doesn't matter
            #    here, so swapping hands has no effect on these.
            if six_seven.update(found.get("Left"), found.get("Right")):
                run_action("Both", Gesture.SIX_SEVEN)
                show_both_until = now + 1.0
            both_text = Gesture.SIX_SEVEN.value if now < show_both_until else None

            # 4. Grabbing. Real and virtual objects go into the same list.
            #    Rebuilt per hand, because the first hand may have just moved
            #    a virtual object.
            for label in HAND_LABELS:
                objects = real + scene.as_scene_objects()
                for event, obj in grabbers[label].update(found.get(label), objects, frame.shape):
                    run_object_event(label, event, obj)

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))  # smoothed
            prev_time = now

            # 5. Draw. Back to front: virtual objects, boxes, hands, HUD.
            scene.draw(frame)
            draw_objects(frame, real, grabbers)
            for hand in hands:
                draw_hand(frame, hand)
            draw_grab_points(frame, grabbers)
            draw_hud(frame, per_hand, fps, swap, yolo_on, both_text)
            cv2.imshow("Gesture Control", frame)

            # 6. Keys.
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or Esc
                break
            elif key == ord("s"):
                swap = not swap
                # Start both hands fresh: otherwise each hand would inherit the
                # other's gesture and held object and fire bogus events.
                stabilizers = {label: GestureStabilizer(hold_frames=6) for label in HAND_LABELS}
                for label, g in grabbers.items():
                    for event, obj in g.release():
                        run_object_event(label, event, obj)
                grabbers = {label: HandGrabber(label) for label in HAND_LABELS}
                print(f"Hands {'swapped' if swap else 'normal'}")
            elif key == ord("y"):
                yolo_on = not yolo_on
                print(f"YOLO {'on' if yolo_on else 'off'}")
            elif key in (ord("b"), ord("c"), ord("i")):
                kind = {ord("b"): "ball", ord("c"): "cube", ord("i"): "sprite"}[key]
                scene.spawn(kind, frame_size=(frame.shape[1], frame.shape[0]))
            elif key == ord("r"):
                for label, g in grabbers.items():
                    for event, obj in g.release():
                        run_object_event(label, event, obj)
                scene.reset(frame.shape[1], frame.shape[0])

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
