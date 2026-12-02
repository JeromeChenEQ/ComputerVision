"""Thin wrapper around MediaPipe's HandLandmarker (Tasks API).

Feed it webcam frames, get back a list of `Hand` objects, each with
21 landmarks (wrist, knuckles, finger joints, fingertips).

Landmark index map (same for left and right hands):

        8   12  16  20      <- fingertips
        7   11  15  19
        6   10  14  18
    4   5   9   13  17      <- knuckles (MCP joints)
    3
    2
    1
            0               <- wrist
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# Pairs of landmark indices joined by a line when drawing the hand skeleton.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # base of palm
]


@dataclass
class Hand:
    # Shape (21, 3). x and y are normalized to [0, 1] relative to the image
    # width/height; z is relative depth (smaller = closer to the camera).
    landmarks: np.ndarray
    handedness: str  # "Left" or "Right"
    score: float     # confidence of the handedness label
    # Shape (21, 3): the same 21 points as a 3D hand shape in meters, centered
    # on the hand (not on the camera). Used by depth.py to work out how far
    # away the hand is.
    world: np.ndarray | None = None

    def pixel(self, idx: int, width: int, height: int) -> tuple[int, int]:
        """Landmark `idx` converted to pixel coordinates."""
        x, y, _ = self.landmarks[idx]
        return int(x * width), int(y * height)


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Download the pretrained model (~7.5 MB) the first time we run."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmark model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    def __init__(self, max_hands: int = 1, min_confidence: float = 0.5):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
            # VIDEO mode tracks hands between frames instead of re-detecting
            # from scratch every frame, which is faster and smoother.
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def process(self, frame_bgr: np.ndarray) -> list[Hand]:
        # OpenCV gives BGR; MediaPipe expects RGB.
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires strictly increasing timestamps.
        ts_ms = max(int(time.monotonic() * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(image, ts_ms)

        hands = []
        for landmarks, world, handedness in zip(result.hand_landmarks,
                                                result.hand_world_landmarks, result.handedness):
            arr = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
            world_arr = np.array([[lm.x, lm.y, lm.z] for lm in world], dtype=np.float32)
            best = handedness[0]
            hands.append(Hand(arr, best.category_name, best.score, world_arr))
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
