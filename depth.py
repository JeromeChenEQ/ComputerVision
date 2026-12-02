"""Depth: how far hands, objects and the scene are from the camera, in cm.

A single webcam can't measure depth, so it's estimated two ways:

1. Hands: HandDistance (every frame, cheap)
   MediaPipe gives each hand twice: as 2D points in the image, and as a 3D
   hand shape in meters. Asking "how far away must that 3D shape be to look
   this big in the image?" gives the distance. That's cv2.solvePnP, the
   standard camera-pose solver. It works whatever angle the hand is at,
   unlike just measuring how big the hand looks. It needs the camera's focal
   length, which we guess from a typical webcam field of view; calibrating
   once (hold your hand at 50 cm, press h) corrects the guess.

2. Everything else: DepthEstimator (background thread, a few times a second)
   Depth Anything V2 (Small, indoor, metric) predicts a distance for every
   pixel. It runs in its own thread, so the video never waits for it.
   Its absolute scale is only roughly right, so DepthAligner continuously
   rescales it so that, where your hand is, it agrees with HandDistance.
   That makes hand and object depths directly comparable, which is what
   depth-aware grabbing needs.

Both feed an "occluder" map: per pixel, how close the nearest real thing is.
Virtual objects are hidden wherever something real is closer.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from hand_tracker import HAND_CONNECTIONS, Hand
from smoothing import OneEuroFilter

ROOT = Path(__file__).parent
CALIBRATION_PATH = ROOT / "models" / "depth_calibration.json"
HF_CACHE = ROOT / "models" / "hf"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

# Typical laptop webcam horizontal field of view. Only a starting guess;
# calibration (press h) corrects for your camera.
DEFAULT_FOV_DEG = 60.0


def focal_length_px(width: int, fov_deg: float = DEFAULT_FOV_DEG) -> float:
    return (width / 2) / math.tan(math.radians(fov_deg) / 2)


# --- 1. Hands ------------------------------------------------------------------

class HandDistance:
    """Distance from the camera to each hand, in cm, smoothed."""

    def __init__(self, scale: float = 1.0, calibrated: bool = False):
        self.scale = scale            # calibration factor
        self.calibrated = calibrated  # False = still using the field-of-view guess
        self._filters: dict[str, OneEuroFilter] = {}
        self._recent: dict[str, deque[float]] = {}  # raw estimates, for calibration

    @classmethod
    def load(cls, path: Path = CALIBRATION_PATH) -> "HandDistance":
        if path.exists():
            return cls(json.loads(path.read_text()).get("hand_scale", 1.0), calibrated=True)
        return cls()

    @staticmethod
    def raw_distance_cm(hand: Hand, width: int, height: int) -> float | None:
        """Uncalibrated distance to the hand's center, or None."""
        if hand.world is None:
            return None
        f = focal_length_px(width)
        camera = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)
        image_pts = (hand.landmarks[:, :2] * [width, height]).astype(np.float64)
        ok, _rvec, tvec = cv2.solvePnP(hand.world.astype(np.float64), image_pts, camera, None,
                                       flags=cv2.SOLVEPNP_SQPNP)
        if not ok or tvec[2, 0] <= 0:
            return None
        return float(tvec[2, 0]) * 100  # meters -> cm

    def estimate(self, label: str, hand: Hand, width: int, height: int, t: float) -> float | None:
        raw = self.raw_distance_cm(hand, width, height)
        if raw is None:
            self.reset(label)
            return None
        self._recent.setdefault(label, deque(maxlen=15)).append(raw)
        f = self._filters.setdefault(label, OneEuroFilter(min_cutoff=1.0, beta=0.05))
        return float(f(np.array([raw * self.scale]), t)[0])

    def reset(self, label: str | None = None) -> None:
        """Forget a hand's history (or all), e.g. when it leaves the view."""
        for d in (self._filters, self._recent):
            if label is None:
                d.clear()
            else:
                d.pop(label, None)

    def calibrate(self, true_cm: float, path: Path = CALIBRATION_PATH) -> bool:
        """Call while a hand is held at `true_cm` from the camera."""
        samples = max(self._recent.values(), key=len, default=None)
        if not samples or len(samples) < 5:
            print("Calibration: hold one hand steady in view for a moment, then press h again.")
            return False
        self.scale = true_cm / float(np.median(samples))
        self.calibrated = True
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"hand_scale": round(self.scale, 4)}, indent=2))
        for f in self._filters.values():
            f.reset()  # don't blend with uncalibrated values
        print(f"Calibrated: hand distance scale {self.scale:.3f} -> {path}")
        return True


def hand_mask(hand: Hand, width: int, height: int) -> np.ndarray:
    """Rough hand silhouette (palm polygon + thick finger lines) as a bool image."""
    pts = (hand.landmarks[:, :2] * [width, height]).astype(np.int32)
    size = float(np.linalg.norm(pts[0] - pts[9]))
    thickness = max(6, int(size * 0.35))
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts[[0, 1, 2, 5, 9, 13, 17]]), 255)
    for a, b in HAND_CONNECTIONS:
        cv2.line(mask, tuple(pts[a]), tuple(pts[b]), 255, thickness)
    return mask > 0


# --- 2. The scene (depth model) ---------------------------------------------------

@dataclass
class DepthResult:
    depth_cm: np.ndarray                    # HxW, the model's raw estimate in cm
    hands: list[tuple[np.ndarray, float | None]]  # (mask, hand cm) at the time of that frame
    time: float                             # when that frame was captured


class DepthEstimator:
    """Runs Depth Anything V2 in a background thread on the newest frame."""

    def __init__(self, input_size: int = 364):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.input_size = input_size  # smaller = faster, blurrier

        def load(cls):
            # Use the downloaded copy if there is one (fast, works offline);
            # only go online the first time (~95 MB into models/hf).
            try:
                return cls.from_pretrained(DEPTH_MODEL, cache_dir=HF_CACHE, local_files_only=True)
            except OSError:
                print("Downloading depth model (first run only) ...")
                return cls.from_pretrained(DEPTH_MODEL, cache_dir=HF_CACHE)

        self.processor = load(AutoImageProcessor)
        self.model = load(AutoModelForDepthEstimation).to(self.device).eval()

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending: tuple | None = None
        self._result: DepthResult | None = None
        self._busy = False
        self._stop = False
        self.last_ms = 0.0  # how long the last prediction took
        threading.Thread(target=self._worker, daemon=True).start()

    @property
    def idle(self) -> bool:
        """True when the worker wants a new frame."""
        with self._lock:
            return not self._busy and self._pending is None

    def submit(self, frame_bgr: np.ndarray, hands: list[tuple[np.ndarray, float | None]]) -> None:
        """Hand over a frame (plus where the hands were in it). Replaces any
        frame that's still waiting: we only ever want the newest."""
        with self._lock:
            self._pending = (frame_bgr.copy(), hands, time.perf_counter())
        self._wake.set()

    def latest(self) -> DepthResult | None:
        with self._lock:
            return self._result

    def close(self) -> None:
        self._stop = True
        self._wake.set()

    def _worker(self) -> None:
        while not self._stop:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                job, self._pending = self._pending, None
                self._busy = job is not None
            if job is None:
                continue
            frame, hands, t = job
            start = time.perf_counter()
            depth = self._predict(frame)
            self.last_ms = (time.perf_counter() - start) * 1000
            with self._lock:
                self._result = DepthResult(depth, hands, t)
                self._busy = False

    def _predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt",
                                size={"height": self.input_size, "width": self.input_size})
        with self._torch.no_grad():
            pred = self.model(pixel_values=inputs["pixel_values"].to(self.device)).predicted_depth
        meters = pred[0].float().cpu().numpy()
        return cv2.resize(meters, (w, h), interpolation=cv2.INTER_LINEAR) * 100  # -> cm


class DepthAligner:
    """Keeps the depth model's scale consistent with the hand distances.

    Each new depth map is compared with the hand distance at the hand's
    pixels (from the same frame), and the ratio is averaged over time.
    """

    def __init__(self):
        self.scale = 1.0
        self._have_estimate = False
        self._last_time = -1.0

    def aligned(self, result: DepthResult) -> np.ndarray:
        if result.time != self._last_time:  # new depth map: learn from it once
            self._last_time = result.time
            for mask, hand_cm in result.hands:
                if hand_cm is None or mask.sum() < 50:
                    continue
                # The hand outline is rough and also covers background between
                # the fingers. The hand is the nearest thing inside it, so use
                # the nearest quarter of the pixels rather than the median.
                model_cm = float(np.percentile(result.depth_cm[mask], 25))
                if model_cm <= 0:
                    continue
                ratio = float(np.clip(hand_cm / model_cm, 0.2, 5.0))
                self.scale = ratio if not self._have_estimate else 0.8 * self.scale + 0.2 * ratio
                self._have_estimate = True
        return result.depth_cm * self.scale


# --- Using the depth ---------------------------------------------------------------

def box_depth(depth_cm: np.ndarray, box: np.ndarray, exclude: np.ndarray | None = None) -> float | None:
    """Typical depth of the object in `box`: median over the box's middle
    half (the edges are mostly background), skipping `exclude` pixels
    (hands in front of the object)."""
    h, w = depth_cm.shape
    x1, y1, x2, y2 = box
    cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
    xa, xb = int(max(cx - bw, 0)), int(min(cx + bw, w))
    ya, yb = int(max(cy - bh, 0)), int(min(cy + bh, h))
    if xa >= xb or ya >= yb:
        return None
    region = depth_cm[ya:yb, xa:xb]
    if exclude is not None:
        region = region[~exclude[ya:yb, xa:xb]]
    if region.size < 20:  # mostly covered by a hand
        return None
    return float(np.median(region))


def build_occluder(shape: tuple[int, ...], depth_cm: np.ndarray | None,
                   stale_hand_masks: list[np.ndarray],
                   hands_now: list[tuple[np.ndarray, float | None]]) -> np.ndarray | None:
    """Per pixel: distance to the nearest real thing (inf = nothing known).

    The depth map is a few frames old, so where the hands *were* it would
    show ghost hands. Those pixels are blanked, then the hands are painted
    in at their current position and distance.
    """
    h, w = shape[:2]
    if depth_cm is None and not any(cm for _, cm in hands_now):
        return None
    occ = np.full((h, w), np.inf, np.float32) if depth_cm is None else depth_cm.astype(np.float32)
    for mask in stale_hand_masks:
        occ[mask] = np.inf
    for mask, cm in hands_now:
        if cm is not None:
            occ[mask] = np.minimum(occ[mask], cm)
    return occ


def colorize(depth_cm: np.ndarray, near: float = 20, far: float = 300) -> np.ndarray:
    """Depth map as a color image: near = warm/bright, far = dark/blue."""
    d = np.clip(depth_cm, near, far)
    closeness = ((far - d) / (far - near) * 255).astype(np.uint8)
    return cv2.applyColorMap(closeness, cv2.COLORMAP_TURBO)
