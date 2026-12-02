"""Fine-tune YOLO on your own labeled webcam frames.

    python train_yolo.py                  # 50 epochs from models/yolo11n.pt
    python train_yolo.py --epochs 100
    python main.py --yolo-model models/yolo_custom.pt   # use the result

Before running: capture frames with p in the app, fix their labels in a
labeling tool, and make sure data/yolo/classes.txt lists your objects
(see yolo_dataset.py and the README).

"Fine-tuning" = starting from weights that already understand images (the
COCO-trained model) and training a bit more on your data. You need far fewer
images than training from scratch: roughly 50-200 per object type, taken in
the lighting, angles and backgrounds you'll actually use.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from yolo_dataset import YOLO_DATA_DIR, load_classes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune YOLO on data/yolo")
    p.add_argument("--data-dir", type=Path, default=YOLO_DATA_DIR)
    p.add_argument("--base", default="models/yolo11n.pt", help="weights to start from")
    p.add_argument("--out", type=Path, default=Path("models/yolo_custom.pt"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--val-split", type=float, default=0.2,
                   help="fraction of images held back to measure accuracy")
    return p.parse_args()


def write_dataset_yaml(root: Path, val_split: float) -> Path:
    """Split images into train/val lists and write the dataset file YOLO reads.
    YOLO finds each image's labels by swapping /images/ for /labels/."""
    root = root.resolve()
    images = sorted(p for p in (root / "images").glob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    # Images without a label file are skipped. An EMPTY label file is kept on
    # purpose: it teaches the model "nothing here" (a background image).
    labeled = [p for p in images if (root / "labels" / f"{p.stem}.txt").exists()]
    if len(labeled) < 5:
        raise SystemExit(f"Only {len(labeled)} labeled images in {root}; capture more (p in the app).")

    random.Random(0).shuffle(labeled)  # fixed seed: same split every run
    n_val = max(1, int(len(labeled) * val_split))
    (root / "val.txt").write_text("\n".join(str(p) for p in labeled[:n_val]) + "\n")
    (root / "train.txt").write_text("\n".join(str(p) for p in labeled[n_val:]) + "\n")

    classes = load_classes(root)
    # Written by hand to avoid a YAML dependency. json.dumps quotes each
    # string, which is also valid YAML (handles names like "cell phone").
    lines = [f"path: {json.dumps(str(root))}", "train: train.txt", "val: val.txt", "names:"]
    lines += [f"  {i}: {json.dumps(name)}" for i, name in enumerate(classes)]
    path = root / "dataset.yaml"
    path.write_text("\n".join(lines) + "\n")
    print(f"{len(labeled) - n_val} train / {n_val} val images, classes: {classes}")
    return path


def main() -> None:
    args = parse_args()
    dataset_yaml = write_dataset_yaml(args.data_dir, args.val_split)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training on {device}" + ("" if device == "mps" else " (slow; consider Google Colab for big runs)"))

    model = YOLO(args.base)
    results = model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=device,
        project=str(args.data_dir.resolve() / "runs"),
        name="train",
        exist_ok=True,
        plots=False,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.out)
    print(f"\nDone. Saved {args.out}\nTry it:  python main.py --yolo-model {args.out}")


if __name__ == "__main__":
    main()
