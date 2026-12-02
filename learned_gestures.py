"""Learn gestures from recordings of your own hand.

The rules in gestures.py are hand-written guesses that fit an "average"
hand. Here you show the app examples instead, and a small classifier
learns what each gesture looks like for you, on your camera.

Workflow (all inside main.py):
  1. Pick a gesture with [ and ], press g, perform it for a few seconds
     (move it around, tilt it, near and far), press g again to stop.
  2. Do that for each gesture you care about. Also record "none": random
     hand poses that are NOT gestures, so the model learns to say "none".
  3. Press k to train. It takes a few seconds, then switches to the
     learned model. Press m to compare against the rules.

You can also train from the terminal:  python learned_gestures.py

Files:
  data/gestures.csv              your recordings (one row per frame)
  models/gesture_classifier.joblib   the trained model
  models/grip_calibration.json   grab thresholds fitted to your fist/open palm
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np

from gestures import Gesture, hand_size
from grab import GRIP_CALIBRATION_PATH, grip_amount

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "gestures.csv"
MODEL_PATH = ROOT / "models" / "gesture_classifier.joblib"

# Every gesture except the movement-based one can be recorded.
RECORDABLE = [g for g in Gesture if g is not Gesture.SIX_SEVEN]

# Below this confidence the learned model answers NONE instead of guessing.
MIN_CONFIDENCE = 0.6


def features(lm: np.ndarray, handedness: str) -> np.ndarray:
    """Turn 21 landmarks into 42 numbers that don't depend on where the hand
    is on screen or how big it looks:
      - move the wrist to (0, 0)
      - divide by hand size
      - mirror left hands so they look like right hands, so one model
        works for both and every recording counts for both hands
    Rotation is kept on purpose: thumbs up vs down differ only by rotation.
    """
    pts = lm[:, :2] - lm[0, :2]
    pts = pts / hand_size(lm)
    if handedness == "Left":
        pts = pts * np.array([-1.0, 1.0])
    return pts.flatten().astype(np.float32)


class GestureRecorder:
    """Appends labeled feature rows to data/gestures.csv."""

    def __init__(self, path: Path = DATA_PATH):
        self.path = path
        self.counts = self._count_existing()

    def add(self, gesture: Gesture, lm: np.ndarray, handedness: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.path.exists()
        with self.path.open("a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["label"] + [f"f{i}" for i in range(42)])
            writer.writerow([gesture.value] + [f"{v:.5f}" for v in features(lm, handedness)])
        self.counts[gesture.value] = self.counts.get(gesture.value, 0) + 1

    def _count_existing(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        if self.path.exists():
            with self.path.open() as f:
                for row in csv.DictReader(f):
                    counts[row["label"]] = counts.get(row["label"], 0) + 1
        return counts


class LearnedGestureClassifier:
    def __init__(self, path: Path = MODEL_PATH):
        self.model = joblib.load(path)

    @staticmethod
    def available(path: Path = MODEL_PATH) -> bool:
        return path.exists()

    def predict(self, lm: np.ndarray, handedness: str) -> tuple[Gesture, float]:
        probs = self.model.predict_proba([features(lm, handedness)])[0]
        best = int(np.argmax(probs))
        if probs[best] < MIN_CONFIDENCE:
            return Gesture.NONE, float(probs[best])
        return Gesture(self.model.classes_[best]), float(probs[best])


def load_dataset(path: Path = DATA_PATH) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as f:
        rows = list(csv.reader(f))[1:]
    y = np.array([r[0] for r in rows])
    X = np.array([[float(v) for v in r[1:]] for r in rows], dtype=np.float32)
    return X, y


def calibrate_grip(X: np.ndarray, y: np.ndarray) -> dict[str, float] | None:
    """Fit grab thresholds to your hand, from recorded fist and open-palm
    samples. Returns None if there aren't enough of either."""
    def amounts(label: str) -> np.ndarray:
        return np.array([grip_amount(x.reshape(21, 2)) for x in X[y == label]])

    fist, open_ = amounts(Gesture.FIST.value), amounts(Gesture.OPEN_PALM.value)
    if len(fist) < 20 or len(open_) < 20:
        return None
    closed_hi = float(np.percentile(fist, 90))   # a loose fist
    open_lo = float(np.percentile(open_, 10))    # a lazy open hand
    if closed_hi >= open_lo:
        print(f"  Grip: fist ({closed_hi:.2f}) and open palm ({open_lo:.2f}) overlap; "
              "keeping default thresholds.")
        return None
    gap = open_lo - closed_hi
    # Close a third of the way into the gap, open again two thirds in.
    # The space between is the hysteresis that stops flickering.
    return {"close_below": round(closed_hi + gap / 3, 3),
            "open_above": round(closed_hi + 2 * gap / 3, 3)}


def train(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH,
          grip_path: Path = GRIP_CALIBRATION_PATH) -> bool:
    """Train the classifier from the recordings. Returns True on success."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split

    if not data_path.exists():
        print("No recordings yet. Record some gestures first (g in the app).")
        return False
    X, y = load_dataset(data_path)
    labels, counts = np.unique(y, return_counts=True)
    print("Samples per gesture:", dict(zip(labels.tolist(), counts.tolist())))
    if len(labels) < 2:
        print("Need at least 2 different gestures to train.")
        return False
    if counts.min() < 10:
        print("Some gestures have fewer than 10 samples; record a few seconds more of those.")
        return False

    # Hold out 20% to report honest accuracy. Note: frames recorded back to
    # back are very similar, so this is optimistic. The real test is live.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0)
    model = RandomForestClassifier(n_estimators=200, random_state=0)
    model.fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test), zero_division=0))

    model.fit(X, y)  # final model uses everything
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Saved {model_path}")

    grip = calibrate_grip(X, y)
    if grip:
        grip_path.write_text(json.dumps(grip, indent=2))
        print(f"Grip calibrated: {grip} -> {grip_path}")
    return True


if __name__ == "__main__":
    train()
