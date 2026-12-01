# ComputerVision: Gesture Control + AR Objects

Control your computer with hand gestures from a webcam, and grab virtual
objects drawn on the video or real objects found by YOLO. Built on
[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker),
[Ultralytics YOLO](https://docs.ultralytics.com/) and OpenCV.

## Setup

Requires Python 3.9–3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # includes PyTorch via ultralytics: a large download
```

## Run

```bash
python main.py
python main.py --swap-hands   # start with Left/Right swapped
python main.py --no-yolo      # start without real-object detection (faster)
```

On first run, the hand model (~7.5 MB) and YOLO weights (~5 MB) download to
`models/`. macOS will ask for camera permission for your terminal or VS Code.

| Key | Does |
|-----|------|
| `b` / `c` / `i` | Add a ball / cube / image (cycles through PNGs in `assets/`) |
| `r` | Reset the virtual objects |
| `y` | Turn YOLO real-object detection on/off |
| `s` | Swap which hand is labeled Left / Right (if your camera has them backwards) |
| `q` / `Esc` | Quit |

YOLO options: `--yolo-model` (default `models/yolo11n.pt`; try `yolo11s.pt` for
more accuracy), `--yolo-conf` (min confidence, default 0.4), `--yolo-every`
(run YOLO every N frames, default 2).

## Gestures

Both hands are tracked, each with its own gesture.

| Gesture | How it's detected |
|---------|-------------------|
| Fist, open palm, point, peace, three, four, pinky up | Which fingers are extended |
| Thumbs up / thumbs down | Thumb only, pointing up or down |
| L shape | Thumb + index, spread at least 55° apart (otherwise it's point) |
| Pinch | Thumb and index tips touching, other fingers down |
| OK | Thumb and index tips touching, other three fingers up |
| 6-7 (both hands) | Both hands bobbing up and down in opposite directions |

## Grabbing objects

Close your hand (fist or pinch) on an object to grab it, and open it to let
go. A ring shows where each hand grabs; it fills in while you're gripping.

- **Virtual objects** (ball, cube, PNGs) move with your hand. Add your own by
  dropping PNGs into `assets/`; transparent backgrounds look best. The file
  name becomes the object's label.
- **Real objects** are whatever YOLO finds in the camera image: the 80 COCO
  types like cup, bottle, cell phone, book. People are ignored. Grabbing one
  registers the grab; if your hand hides it from YOLO, it's still tracked
  until you let go.

YOLO only sees the camera image, never the virtual objects, which report
their own positions. Both end up as the same `SceneObject` type, so grabbing
works the same on either.

## Actions

Nothing is mapped yet, so every event is printed: `[Left] fist`,
`[Both] six_seven`, `[Right] grab ball (virtual)`, `[Right] release cup (real)`.
Map them in `actions.py`:
- `ACTIONS`: `(hand, gesture) → function`
- `OBJECT_ACTIONS`: `(hand, "grab"/"release", label) → function(obj)`; `"*"` matches any label

## How it works

```
camera ─► mirror ─► hands (MediaPipe) ─┬─► gestures ─────────► actions
                 └► real objects (YOLO)─┼─► grabs ────────────► actions
                    virtual objects ────┘
then draw: virtual objects, YOLO boxes, hands, HUD
```

| File | What it does |
|------|--------------|
| `main.py` | Webcam loop, drawing, keyboard handling |
| `hand_tracker.py` | Wraps MediaPipe: frame in, list of `Hand` (21 landmarks) out |
| `gestures.py` | Geometry rules: which fingers are extended → gesture name; `GestureStabilizer` debounces flicker |
| `motion.py` | Gestures made of movement over time (`SixSevenDetector`) |
| `detector.py` | Wraps YOLO: frame in, list of real `SceneObject`s out |
| `virtual.py` | Virtual objects (ball, cube, PNG sprites) and the scene that holds them |
| `objects.py` | `SceneObject`: the shared type for real and virtual objects |
| `grab.py` | Per-hand grab logic: grip detection, grab / hold / release |
| `actions.py` | What gestures and grabs do (empty for now) |

## Things to try next

- Tune the constants at the top of `gestures.py` and `grab.py` for your camera.
- Give released virtual objects physics (gravity, throwing with hand speed).
- Pass objects between hands, or stretch one with two hands.
- Use `pinch_ratio()` as a continuous slider (volume, brightness).
- Recognize your *specific* objects (not just "cup") by adding DINOv3
  features on top of YOLO boxes.
