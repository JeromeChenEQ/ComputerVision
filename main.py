"""Webcam gesture control + AR objects: the main loop.

    python main.py                # everything on
    python main.py --no-yolo      # start without real-object detection

Tracks both hands. Each hand gets its own gesture and debouncer, so the left
and right hands can trigger different actions (see actions.py). Virtual
objects are drawn on the video; close your hand on one to grab it and move
it around, including toward and away from the camera. Real objects found
by YOLO can be grabbed too (they just don't move, since they're real).

Keys (in the video window):
  Scene
    b / c / i  add a ball / cube / image (PNGs from assets/), at your hand's depth
    r          reset the virtual objects
    y          turn YOLO real-object detection on/off
    s          swap which hand is called Left / Right
    q / Esc    quit
  Depth (see depth.py)
    h          calibrate: hold one hand 50 cm from the camera, press h
    d          turn the depth model on/off (hand distances always work)
    v          show/hide the depth map
  Training (see README "Improving accuracy")
    [ / ]      choose which gesture to record
    g          start/stop recording that gesture
    k          train the gesture model from your recordings
    m          switch gesture recognition: rules <-> learned
    p          save the camera frame for YOLO training

Each frame:
    camera ─► mirror ─┬► hands (MediaPipe) ─► smooth ─► hand distance ─┐
                      ├► real objects (YOLO) ─────────────────┐        │
                      └► depth model (background thread) ─────┴► object depths
    hands + objects (real and virtual, with depth) ─► gestures, grabs ─► actions
    then draw: virtual objects (hidden behind closer real things), boxes, hands, HUD
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import cv2
import numpy as np

from actions import run_action, run_object_event
from depth import (DepthAligner, DepthEstimator, HandDistance, box_depth, build_occluder,
                   colorize, hand_mask)
from detector import YoloDetector
from gestures import Gesture, GestureStabilizer, classify, pinch_ratio
from grab import GripThresholds, HandGrabber, grip_amount
from hand_tracker import HAND_CONNECTIONS, Hand, HandTracker
from learned_gestures import RECORDABLE, GestureRecorder, LearnedGestureClassifier, train
from motion import SixSevenDetector
from objects import SceneObject
from smoothing import OneEuroFilter
from virtual import DEFAULT_DEPTH_CM, VirtualScene
from yolo_dataset import count_images, save_training_frame

HAND_LABELS = ("Left", "Right")
HUD_COLORS = {"Left": (255, 180, 0), "Right": (0, 180, 255)}  # BGR
REAL_BOX_COLOR = (200, 200, 200)
REC_COLOR = (0, 0, 255)
HINT_COLOR = (0, 0, 255)
KEY_HELP = [
    "b/c/i add  r reset  y yolo  s swap  h calibrate  d depth  v depth view  q quit",
    "[/] pick gesture  g record  k train  m rules/learned  p yolo photo",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hand gesture control + AR objects")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--swap-hands", action="store_true",
                   help="start with Left/Right swapped (toggle any time with 's')")
    p.add_argument("--gestures", choices=["auto", "rules", "learned"], default="auto",
                   help="gesture recognizer; auto = learned if a trained model exists")
    p.add_argument("--no-smoothing", action="store_true",
                   help="turn off landmark smoothing (to compare)")
    p.add_argument("--no-yolo", action="store_true",
                   help="start with YOLO off (toggle any time with 'y')")
    p.add_argument("--yolo-model", default="models/yolo11n.pt",
                   help="YOLO weights; downloaded automatically if missing")
    p.add_argument("--yolo-conf", type=float, default=0.4,
                   help="minimum YOLO confidence to show a detection (0-1)")
    p.add_argument("--yolo-every", type=int, default=2,
                   help="run YOLO every N frames (higher = smoother video, laggier boxes)")
    p.add_argument("--no-depth-model", action="store_true",
                   help="don't load the depth model (hand distances still work)")
    p.add_argument("--depth-size", type=int, default=364,
                   help="depth model input size; smaller = faster, blurrier (multiple of 14)")
    p.add_argument("--calibration-cm", type=float, default=50.0,
                   help="distance you hold your hand at when pressing h")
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


def cm_text(cm: float | None) -> str:
    return f"{cm:.0f}cm" if cm is not None else "?cm"


# --- Drawing -----------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(frame, text: str, org, scale: float, color, thickness: int = 2) -> None:
    """Text with a black outline, so it's readable on any background."""
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_hand(frame, hand: Hand, hand_cm: float | None) -> None:
    h, w = frame.shape[:2]
    pts = [hand.pixel(i, w, h) for i in range(21)]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
    for i, pt in enumerate(pts):
        color = (0, 0, 255) if i in (4, 8, 12, 16, 20) else (0, 200, 0)  # tips red
        cv2.circle(frame, pt, 5, color, -1)
    put_text(frame, f"{hand.handedness} {cm_text(hand_cm)}", (pts[0][0] - 30, pts[0][1] + 25),
             0.6, HUD_COLORS[hand.handedness])


def draw_box(frame, obj: SceneObject, color, thickness: int, text: str) -> None:
    """Box with its label on a solid tag above it (inside it if at the top edge)."""
    x1, y1, x2, y2 = (int(v) for v in obj.box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    (tw, th), base = cv2.getTextSize(text, FONT, 0.55, 1)
    ty = y1 - 4 if y1 - th - base - 4 > 0 else y1 + th + 4
    cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + base), color, -1)
    cv2.putText(frame, text, (x1 + 3, ty), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def draw_objects(frame, real: list[SceneObject], virtual: list[SceneObject],
                 grabbers: dict[str, HandGrabber]) -> None:
    for obj in real:
        depth = f" {cm_text(obj.depth_cm)}" if obj.depth_cm is not None else ""
        draw_box(frame, obj, REAL_BOX_COLOR, 1, f"{obj.label} {obj.confidence:.2f}{depth}")
    for obj in virtual:  # small distance label under each virtual object
        x = int(obj.center[0]) - 18
        put_text(frame, cm_text(obj.depth_cm), (x, int(obj.box[3]) + 16), 0.45, (255, 255, 255), 1)
    for label, g in grabbers.items():
        # Whatever each hand is holding gets a thick box in that hand's color.
        if g.held is not None:
            draw_box(frame, g.held, HUD_COLORS[label], 3,
                     f"{label}: {g.held.label} {cm_text(g.held.depth_cm)}")
        # Over an object, but at the wrong depth: say which way to move.
        elif g.hint is not None and g.hint[1] is not None:
            obj, gap = g.hint
            way = "reach further" if gap < 0 else "pull hand back"
            draw_box(frame, obj, HINT_COLOR, 2, f"{way} {abs(gap):.0f}cm")


def draw_grab_points(frame, grabbers: dict[str, HandGrabber]) -> None:
    """A ring where each hand would grab; filled while the hand is gripping."""
    for label, g in grabbers.items():
        if g.point is not None:
            center = tuple(int(v) for v in g.point)
            cv2.circle(frame, center, 12, HUD_COLORS[label], -1 if g.gripping else 2)


def draw_depth_view(frame, depth_cm: np.ndarray) -> None:
    """Small color depth map at the top right, below the status line (near = warm)."""
    h, w = frame.shape[:2]
    pw, ph = w // 3, h // 3
    top = 42
    view = cv2.resize(colorize(depth_cm), (pw, ph), interpolation=cv2.INTER_AREA)
    frame[top:top + ph, w - pw - 8:w - 8] = view
    cv2.rectangle(frame, (w - pw - 8, top), (w - 8, top + ph), (255, 255, 255), 1)
    put_text(frame, "depth: near=red far=blue", (w - pw - 4, top + ph - 6), 0.4, (255, 255, 255), 1)


# --- App -----------------------------------------------------------------------

class App:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        print("Loading YOLO ...")
        self.detector = YoloDetector(args.yolo_model, confidence=args.yolo_conf,
                                     every_n_frames=args.yolo_every)
        self.yolo_on = not args.no_yolo
        self.scene = VirtualScene()
        self.scene_ready = False  # laid out on the first frame, once we know its size
        self.swap = args.swap_hands
        self.six_seven = SixSevenDetector()
        self.show_both_until = 0.0  # keep "Both: six_seven" on screen briefly
        self.fps = 0.0
        self.prev_time = time.perf_counter()

        # Depth: hand distances always; the depth model if it loads.
        self.hand_distance = HandDistance.load()
        self.depth: DepthEstimator | None = None
        if not args.no_depth_model:
            print("Loading depth model ...")
            try:
                self.depth = DepthEstimator(args.depth_size)
            except Exception as e:  # e.g. not downloaded and offline
                print(f"Depth model unavailable ({e.__class__.__name__}: {e}). "
                      "Continuing with hand distances only.")
        self.depth_on = self.depth is not None
        self.aligner = DepthAligner()
        self.show_depth_view = False
        self.hand_cm: dict[str, float | None] = {}

        # Gesture recognition: rules (gestures.py) or learned (learned_gestures.py).
        self.learned: LearnedGestureClassifier | None = None
        if args.gestures != "rules" and LearnedGestureClassifier.available():
            self.learned = LearnedGestureClassifier()
        if args.gestures == "learned" and self.learned is None:
            print("No trained gesture model yet; using rules. Record gestures and press k.")
        self.gesture_mode = "learned" if self.learned else "rules"

        # Recording training examples.
        self.recorder = GestureRecorder()
        self.recording = False
        self.rec_index = 0  # which entry of RECORDABLE we're recording

        self.reset_hands()

    def close(self) -> None:
        if self.depth is not None:
            self.depth.close()

    def reset_hands(self) -> None:
        """Fresh per-hand state. Called at start and when hands are swapped,
        since each hand would otherwise inherit the other's state."""
        self.stabilizers = {label: GestureStabilizer(hold_frames=6) for label in HAND_LABELS}
        self.grabbers = {label: HandGrabber(label, GripThresholds.load()) for label in HAND_LABELS}
        self.smoothers = {label: OneEuroFilter() for label in HAND_LABELS}
        self.hand_distance.reset()

    def release_all(self) -> None:
        for label, g in self.grabbers.items():
            for event, obj in g.release():
                run_object_event(label, event, obj)

    def recognize(self, hand: Hand) -> Gesture:
        if self.gesture_mode == "learned" and self.learned is not None:
            gesture, _confidence = self.learned.predict(hand.landmarks, hand.handedness)
            return gesture
        return classify(hand.landmarks)

    def smooth(self, found: dict[str, Hand], now: float) -> dict[str, Hand]:
        if self.args.no_smoothing:
            return found
        out = {}
        for label in HAND_LABELS:
            if label in found:
                hand = found[label]
                out[label] = dataclasses.replace(
                    hand, landmarks=self.smoothers[label](hand.landmarks, now))
            else:
                self.smoothers[label].reset()  # hand gone: don't blend with old position
        return out

    def update_depth(self, found: dict[str, Hand], now: float) -> tuple[np.ndarray | None, list]:
        """Hand distances, hand masks, and the latest (aligned) depth map.
        Returns (depth map in cm or None, hand masks the depth map was made with)."""
        h, w = self.clean_frame.shape[:2]
        self.hand_cm = {}
        for label in HAND_LABELS:
            if label in found:
                self.hand_cm[label] = self.hand_distance.estimate(label, found[label], w, h, now)
            else:
                self.hand_distance.reset(label)
        self.hand_masks = {label: hand_mask(hand, w, h) for label, hand in found.items()}

        if not self.depth_on:
            return None, []
        if self.depth.idle:  # hand it the newest frame, with where the hands are in it
            self.depth.submit(self.clean_frame,
                              [(self.hand_masks[l], self.hand_cm.get(l)) for l in found])
        result = self.depth.latest()
        if result is None:
            return None, []
        return self.aligner.aligned(result), [mask for mask, _ in result.hands]

    def step(self, frame, tracker: HandTracker) -> None:
        """Process one frame: detect, measure depth, recognize, grab, draw."""
        if not self.scene_ready:
            self.scene.reset(frame.shape[1], frame.shape[0])
            self.scene_ready = True
        now = time.perf_counter()

        # 1. Look at the clean camera image, before anything is drawn on it,
        #    so YOLO and the depth model only ever see the real world.
        self.clean_frame = frame.copy()
        hands = apply_swap(tracker.process(frame), self.swap)
        found = self.smooth(hands_by_label(hands), now)
        self.real = self.detector.detect(frame) if self.yolo_on else []

        # 2. Depth: hands every frame, real objects from the depth map.
        self.depth_map, stale_masks = self.update_depth(found, now)
        if self.depth_map is not None:
            exclude = np.logical_or.reduce(stale_masks) if stale_masks else None
            for obj in self.real:
                obj.depth_cm = box_depth(self.depth_map, obj.box, exclude)

        # 3. Recording training examples (every frame, every visible hand).
        if self.recording:
            for hand in found.values():
                self.recorder.add(RECORDABLE[self.rec_index], hand.landmarks, hand.handedness)

        # 4. Per-hand gestures.
        per_hand = {}
        for label in HAND_LABELS:
            hand = found.get(label)
            # A hand that's out of view counts as NONE, which also resets
            # its debouncer.
            raw = self.recognize(hand) if hand else Gesture.NONE
            confirmed = self.stabilizers[label].update(raw)
            if confirmed is not None and confirmed is not Gesture.NONE:
                run_action(label, confirmed)
            per_hand[label] = {
                "raw": raw,
                "confirmed": self.stabilizers[label].current,
                "pinch": pinch_ratio(hand.landmarks) if hand else None,
                "grip": grip_amount(hand.landmarks) if hand else None,
            }

        # 5. Two-hand movement gestures. Left/right order doesn't matter here.
        if self.six_seven.update(found.get("Left"), found.get("Right")):
            run_action("Both", Gesture.SIX_SEVEN)
            self.show_both_until = now + 1.0

        # 6. Grabbing. Real and virtual objects go into the same list.
        #    Rebuilt per hand, because the first hand may have just moved
        #    a virtual object.
        for label in HAND_LABELS:
            objects = self.real + self.scene.as_scene_objects()
            events = self.grabbers[label].update(found.get(label), objects, frame.shape,
                                                 self.hand_cm.get(label))
            for event, obj in events:
                run_object_event(label, event, obj)

        self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(now - self.prev_time, 1e-6))  # smoothed
        self.prev_time = now

        # 7. Draw. Virtual objects are hidden wherever something real is closer,
        #    except that the hand holding an object never hides it (it's at
        #    the same depth, so it would flicker in and out).
        def occluder_with(labels):
            return build_occluder(frame.shape, self.depth_map, stale_masks,
                                  [(self.hand_masks[l], self.hand_cm.get(l)) for l in labels])
        occluder = occluder_with(found)
        held = {g.held.virtual: occluder_with([l for l in found if l != label])
                for label, g in self.grabbers.items()
                if g.held is not None and g.held.virtual is not None}
        self.scene.draw(frame, occluder, held)
        draw_objects(frame, self.real, self.scene.as_scene_objects(), self.grabbers)
        for label, hand in found.items():
            draw_hand(frame, hand, self.hand_cm.get(label))
        draw_grab_points(frame, self.grabbers)
        if self.show_depth_view and self.depth_map is not None:
            draw_depth_view(frame, self.depth_map)
        self.draw_hud(frame, per_hand, now)

    def draw_hud(self, frame, per_hand: dict[str, dict], now: float) -> None:
        if self.depth is None:
            depth = "hands only"
        elif not self.depth_on:
            depth = "off"
        else:
            depth = f"{self.depth.last_ms:.0f}ms"
        calib = "" if self.hand_distance.calibrated else " (uncalibrated: h)"
        status = (f"fps {self.fps:.0f}  hands {'SWAPPED' if self.swap else 'normal'}  "
                  f"yolo {'on' if self.yolo_on else 'off'}  gestures {self.gesture_mode}  "
                  f"depth {depth}{calib}")
        put_text(frame, status, (10, 30), 0.5, (0, 255, 255), 1)
        row = 1
        for label in HAND_LABELS:
            info = per_hand[label]
            extra = ""
            if info["grip"] is not None:
                extra = f"  grip {info['grip']:.2f}  pinch {info['pinch']:.2f}"
            text = f"{label}: {info['raw'].value} / {info['confirmed'].value}{extra}"
            put_text(frame, text, (10, 30 + row * 26), 0.6, HUD_COLORS[label])
            row += 1
        if now < self.show_both_until:
            put_text(frame, f"Both: {Gesture.SIX_SEVEN.value}", (10, 30 + row * 26), 0.8, (0, 255, 0))
            row += 1

        # Recording status: what's selected, how many samples so far.
        target = RECORDABLE[self.rec_index].value
        count = self.recorder.counts.get(target, 0)
        if self.recording:
            cv2.circle(frame, (20, 30 + row * 26 - 6), 8, REC_COLOR, -1)
            put_text(frame, f"REC {target}  ({count} samples)  g to stop",
                     (34, 30 + row * 26), 0.6, REC_COLOR)
        else:
            put_text(frame, f"record: {target} ({count})  yolo photos: {count_images()}",
                     (10, 30 + row * 26), 0.5, (200, 200, 200), 1)

        h, w = frame.shape[:2]
        bar = 24 * len(KEY_HELP) + 6
        cv2.rectangle(frame, (0, h - bar), (w, h), (0, 0, 0), -1)
        for i, line in enumerate(KEY_HELP):
            cv2.putText(frame, line, (10, h - bar + 20 + i * 24), FONT, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)

    def handle_key(self, key: int) -> bool:
        """Returns False to quit."""
        if key in (ord("q"), 27):  # q or Esc
            return False
        frame_size = (self.clean_frame.shape[1], self.clean_frame.shape[0])

        # Scene
        if key == ord("s"):
            self.swap = not self.swap
            self.release_all()
            self.reset_hands()
            print(f"Hands {'swapped' if self.swap else 'normal'}")
        elif key == ord("y"):
            self.yolo_on = not self.yolo_on
            print(f"YOLO {'on' if self.yolo_on else 'off'}")
        elif key in (ord("b"), ord("c"), ord("i")):
            kind = {ord("b"): "ball", ord("c"): "cube", ord("i"): "sprite"}[key]
            # Appear at the depth of a visible hand, so it's within reach.
            depths = [cm for cm in self.hand_cm.values() if cm is not None]
            self.scene.spawn(kind, frame_size=frame_size,
                             depth_cm=depths[0] if depths else DEFAULT_DEPTH_CM)
        elif key == ord("r"):
            self.release_all()
            self.scene.reset(*frame_size)

        # Depth
        elif key == ord("h"):
            self.hand_distance.calibrate(self.args.calibration_cm)
        elif key == ord("d"):
            if self.depth is None:
                print("Depth model isn't loaded (started with --no-depth-model or failed to load).")
            else:
                self.depth_on = not self.depth_on
                print(f"Depth model {'on' if self.depth_on else 'off'}")
        elif key == ord("v"):
            self.show_depth_view = not self.show_depth_view

        # Training
        elif key in (ord("["), ord("]")) and not self.recording:
            step = 1 if key == ord("]") else -1
            self.rec_index = (self.rec_index + step) % len(RECORDABLE)
        elif key == ord("g"):
            self.recording = not self.recording
            target = RECORDABLE[self.rec_index].value
            print(f"{'Recording' if self.recording else 'Stopped recording'} '{target}' "
                  f"({self.recorder.counts.get(target, 0)} samples)")
        elif key == ord("k"):
            self.recording = False
            print("Training gesture model ...")
            if train():
                self.learned = LearnedGestureClassifier()
                self.gesture_mode = "learned"
                for g in self.grabbers.values():  # pick up a new grip calibration
                    g.thresholds = GripThresholds.load()
        elif key == ord("m"):
            if self.learned is None:
                print("No trained gesture model yet. Record gestures (g) and train (k).")
            else:
                self.gesture_mode = "rules" if self.gesture_mode == "learned" else "learned"
                print(f"Gestures: {self.gesture_mode}")
        elif key == ord("p"):
            path = save_training_frame(self.clean_frame, self.real)
            print(f"Saved YOLO training photo {path.name} ({count_images()} total)")
        return True


def main() -> None:
    args = parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            "Could not open the webcam. On macOS, allow camera access for your "
            "terminal / VS Code in System Settings > Privacy & Security > Camera."
        )

    app = App(args)
    try:
        with HandTracker(max_hands=2) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # Mirror the image so it acts like a mirror. MediaPipe's
                # Left/Right labels assume mirrored input, so do this BEFORE
                # detection.
                frame = cv2.flip(frame, 1)
                app.step(frame, tracker)
                cv2.imshow("Gesture Control", frame)
                if not app.handle_key(cv2.waitKey(1) & 0xFF):
                    break
    finally:
        app.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
