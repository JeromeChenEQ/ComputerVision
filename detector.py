"""Real-world object detection with YOLO (Ultralytics).

The default model, yolo11n ("n" = nano, the smallest and fastest), knows the
80 COCO object types: cup, bottle, cell phone, book, scissors, apple, ...
Weights download to models/ the first time. For a more accurate but slower
model, pass e.g. --yolo-model models/yolo11s.pt.
"""

from __future__ import annotations

import numpy as np
import torch
from ultralytics import YOLO

from objects import SceneObject


class YoloDetector:
    def __init__(self, model_path: str = "models/yolo11n.pt", confidence: float = 0.4,
                 every_n_frames: int = 2, ignore: tuple[str, ...] = ("person",)):
        """
        every_n_frames  run YOLO only every Nth frame and reuse the last result
                        in between; keeps the video smooth on a CPU
        ignore          labels to drop. "person" is you, which isn't useful here.
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.every_n_frames = max(1, every_n_frames)
        self.ignore = set(ignore)
        # Use the Mac GPU (Metal) if available, otherwise the CPU.
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._frame_count = 0
        self._last: list[SceneObject] = []

    def detect(self, frame_bgr: np.ndarray) -> list[SceneObject]:
        self._frame_count += 1
        if (self._frame_count - 1) % self.every_n_frames == 0:
            self._last = self._run(frame_bgr)
        return self._last

    def _run(self, frame_bgr: np.ndarray) -> list[SceneObject]:
        result = self.model.predict(frame_bgr, conf=self.confidence,
                                    device=self.device, verbose=False)[0]
        boxes = result.boxes
        found = []
        for box, cls, conf in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(),
                                  boxes.conf.cpu().numpy()):
            label = result.names[int(cls)]
            if label not in self.ignore:
                found.append(SceneObject(label, box.astype(np.float32), "real", float(conf)))
        return found
