"""Collect webcam frames for fine-tuning YOLO.

Press p in the app to save the current camera frame (clean, without
anything drawn on it) to data/yolo/images/. Alongside it, YOLO's current
detections are saved as a starting label file in data/yolo/labels/, so in
the labeling tool you only fix mistakes instead of drawing every box.

Which object types you're training is set in data/yolo/classes.txt, one name
per line. The line number is the class id (first line = 0). Only detections
whose name is in that file are pre-labeled. Edit it before labeling: you can
keep COCO names ("cup") to improve those, or add your own ("my_mug"), which
you'll then box by hand in the labeling tool.

Label format (YOLO): one line per object,
    <class id> <center x> <center y> <width> <height>
all relative to the image size (0-1).
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from objects import SceneObject

YOLO_DATA_DIR = Path(__file__).parent / "data" / "yolo"
DEFAULT_CLASSES = ["cup", "bottle", "cell phone"]  # starting point; edit classes.txt


def load_classes(root: Path = YOLO_DATA_DIR) -> list[str]:
    path = root / "classes.txt"
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(DEFAULT_CLASSES) + "\n")
        print(f"Created {path} with {DEFAULT_CLASSES}. Edit it to list your objects.")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def to_yolo_line(class_id: int, box: np.ndarray, width: int, height: int) -> str:
    x1, y1, x2, y2 = np.clip(box, 0, [width, height, width, height])
    cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
    w, h = (x2 - x1) / width, (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def save_training_frame(frame: np.ndarray, detections: list[SceneObject],
                        root: Path = YOLO_DATA_DIR) -> Path:
    """Save the frame + pre-labels. Returns the image path."""
    classes = load_classes(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    suffix = 0
    while (root / "images" / f"{stamp}.jpg").exists():  # never overwrite a photo
        suffix += 1
        stamp = stamp.split("_")[0] + f"_{suffix}"
    image_path = root / "images" / f"{stamp}.jpg"
    cv2.imwrite(str(image_path), frame)

    h, w = frame.shape[:2]
    lines = [to_yolo_line(classes.index(d.label), d.box, w, h)
             for d in detections if d.source == "real" and d.label in classes]
    (root / "labels" / f"{stamp}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return image_path


def count_images(root: Path = YOLO_DATA_DIR) -> int:
    folder = root / "images"
    return len(list(folder.glob("*.jpg"))) if folder.exists() else 0
