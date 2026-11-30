# ComputerVision: Gesture Control

Control your computer with hand gestures from a webcam, using
[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
and OpenCV.

## Setup

Requires Python 3.9–3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py          # dry run: detects gestures, prints what it would do
python main.py --live   # actually changes the system volume (macOS)
```

On first run the model (~7.5 MB) is downloaded to `models/`. macOS will ask
for camera permission for your terminal or VS Code. Press `q` or `Esc` to quit.

| Gesture     | Default action |
|-------------|----------------|
| Thumbs up   | Volume +10     |
| Peace sign  | Volume −10     |
| Fist        | Toggle mute    |
| Open palm, point, pinch | Printed only (yours to map) |

## How it works

```
webcam frame ─► hand_tracker.py ─► gestures.py ─► actions.py
  (OpenCV)      21 landmarks/hand   classify +       run the mapped
                (MediaPipe)         debounce         function
```

| File | What it does |
|------|--------------|
| `main.py` | Webcam loop, drawing, keyboard handling |
| `hand_tracker.py` | Wraps MediaPipe: frame in, list of `Hand` (21 landmarks) out |
| `gestures.py` | Geometry rules: which fingers are extended → gesture name; `GestureStabilizer` debounces flicker |
| `actions.py` | Gesture → function mapping (`ACTIONS` dict) |

## Things to try next

- Tune `PINCH_THRESHOLD` and `hold_frames` for your camera.
- Use `pinch_ratio()` as a continuous slider (volume, brightness).
- Move the mouse with the index fingertip (`pyautogui`).
- Add two-hand gestures (`--max-hands 2`).
- Record landmarks and train a small classifier for custom gestures.
