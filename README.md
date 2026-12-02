# ComputerVision: Gesture Control + AR Objects

Control your computer with hand gestures from a webcam, and grab virtual
objects drawn on the video or real objects found by YOLO, in 3D: it
estimates how far your hands and objects are from the camera. Built on
[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker),
[Ultralytics YOLO](https://docs.ultralytics.com/),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and OpenCV.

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

On first run, the hand model (~7.5 MB), YOLO weights (~5 MB) and depth model
(~95 MB, from Hugging Face) download to `models/`. macOS will ask for camera
permission for your terminal or VS Code.

| Key | Does |
|-----|------|
| `b` / `c` / `i` | Add a ball / cube / image (cycles through PNGs in `assets/`), at your hand's depth |
| `r` | Reset the virtual objects |
| `y` | Turn YOLO real-object detection on/off |
| `s` | Swap which hand is labeled Left / Right (if your camera has them backwards) |
| `h` | Calibrate depth: hold one hand 50 cm from the camera and press `h` |
| `d` | Turn the depth model on/off (hand distances always work) |
| `v` | Show / hide the depth map |
| `q` / `Esc` | Quit |
| `[` / `]` | Choose which gesture to record |
| `g` | Start / stop recording that gesture |
| `k` | Train the gesture model from your recordings |
| `m` | Switch gesture recognition between rules and learned |
| `p` | Save the camera frame as a YOLO training photo |

Other options: `--gestures rules|learned|auto`, `--no-smoothing`,
`--no-depth-model`, `--depth-size` (depth model input, default 364; smaller is
faster), `--calibration-cm` (distance for `h`, default 50).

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

## Depth

Every hand and object gets a distance from the camera, shown in cm on screen.

- **Grabbing in 3D.** Your hand has to be at the object's depth, not just over
  it on screen (within about ±8 cm, more for far objects). If you're over an
  object at the wrong depth, it's outlined in red with a hint: *reach
  further* or *pull hand back*. If a depth is unknown, it falls back to the
  2D check.
- **3D virtual objects.** Each has a depth and is drawn at the matching size.
  Pull a held object toward the camera and it grows; push it away and it
  shrinks. New objects appear at your hand's depth, so they're within reach.
- **Hiding.** A virtual object is hidden wherever something real is closer:
  your other hand, your body, a cup. The hand holding an object never hides it.

How it's estimated (a single webcam can't measure depth directly):

| What | How | Speed |
|------|-----|-------|
| Hands | MediaPipe's 3D hand shape fitted to the 2D image (`cv2.solvePnP`) | every frame |
| Objects and scene | Depth Anything V2 Small (indoor, metric) predicts a depth per pixel; rescaled continuously to agree with your hand's distance | background thread, a few times per second |

**Calibrate once:** the hand distance assumes a typical webcam field of view
until you calibrate. Hold one hand flat, facing the camera, 50 cm away (use a
ruler or tape measure), and press `h`. This is saved to
`models/depth_calibration.json`. The HUD says `uncalibrated` until you do.
Press `v` to see the depth map.

Accuracy is roughly ±10–20%: good enough for "is my hand at the object", not
for measuring things. The depth model sees the scene a few frames late, so
fast-moving real objects lag; hands don't, since they're measured every frame.

## Actions

Nothing is mapped yet, so every event is printed: `[Left] fist`,
`[Both] six_seven`, `[Right] grab ball (virtual)`, `[Right] release cup (real)`.
Map them in `actions.py`:
- `ACTIONS`: `(hand, gesture) → function`
- `OBJECT_ACTIONS`: `(hand, "grab"/"release", label) → function(obj)`; `"*"` matches any label

## Improving accuracy

### Gestures: learn your hand
The built-in rules are guesses for an average hand. To teach it yours:

1. Pick a gesture with `[` / `]` (shown on screen), press `g`, and perform it
   for 5–10 seconds. Move it around, tilt it a little, near and far. Press
   `g` again to stop. Keep your other hand out of view, since every visible
   hand is recorded.
2. Repeat for each gesture you use. **Also record `none`**: random hand
   poses that aren't gestures. Without it, the model forces every pose into
   some gesture.
3. Press `k`. It trains in seconds, prints accuracy per gesture, and switches
   to the learned model. Press `m` to compare with the rules.

Recordings add up in `data/gestures.csv`, so you can record more for any
gesture it confuses and press `k` again. Left-hand recordings are mirrored,
so they train the right hand too. You can also train from the terminal:
`python learned_gestures.py`.

### Grabbing: calibrated to your grip
The HUD shows each hand's live `grip` value (about 1.0 open, 0.3 fist). Grabbing
uses two thresholds: close below 0.6 to grab, open above 0.8 to release. The
gap between them stops flickering. If you've recorded `fist` and `open_palm`,
pressing `k` also fits these thresholds to your hand
(`models/grip_calibration.json`). Hand points are also smoothed (One Euro
filter); compare with `--no-smoothing`.

### YOLO: fine-tune on your objects
1. **List your objects** in `data/yolo/classes.txt`, one per line (it's
   created with an example list on the first `p`). Use COCO names like `cup`
   to improve existing ones, or new names like `my_mug` to add your own.
2. **Capture**: press `p` to save the clean camera frame to
   `data/yolo/images/`. YOLO's current guesses for listed objects are saved
   as starting labels in `data/yolo/labels/`. Aim for 50–200 photos per
   object: different angles, distances, lighting, partly held in your
   hand. Include some photos without the objects too.
3. **Label**: open the images and labels in a labeling tool that supports YOLO
   format, such as [Label Studio](https://labelstud.io/) (runs locally) or
   [Roboflow](https://roboflow.com/) (web; uploads your photos). Fix wrong
   boxes and draw missing ones, using the same class names as `classes.txt`.
   Export in YOLO format back into `data/yolo/labels/`.
4. **Train**: `python train_yolo.py` (add `--epochs 100` for more). This uses the
   Mac GPU if available. CPU works but is slow; for big runs Google Colab is
   free. The result is saved to `models/yolo_custom.pt`.
5. **Use it**: `python main.py --yolo-model models/yolo_custom.pt`

Note: a model fine-tuned only on your classes forgets the other COCO
objects. That's usually what you want.

`data/` is in `.gitignore`, since it holds webcam photos of you and your room.

## How it works

```
camera ─► mirror ─┬► hands (MediaPipe) ─► smooth ─► hand distance ─┐
                  ├► real objects (YOLO) ─────────────────┐        │
                  └► depth model (background thread) ─────┴► object depths
hands + objects (real and virtual, with depth) ─► gestures, grabs ─► actions
then draw: virtual objects (hidden behind closer real things), boxes, hands, HUD
```

| File | What it does |
|------|--------------|
| `main.py` | Webcam loop (`App`), drawing, keyboard handling |
| `smoothing.py` | One Euro filter that steadies the hand points |
| `depth.py` | Hand distance, depth model (threaded), alignment, occlusion map |
| `learned_gestures.py` | Record your gestures, train/use a classifier, calibrate grip |
| `yolo_dataset.py` | Save webcam frames + starting labels for YOLO training |
| `train_yolo.py` | Fine-tune YOLO on `data/yolo` |
| `hand_tracker.py` | Wraps MediaPipe: frame in, list of `Hand` (21 landmarks) out |
| `gestures.py` | Geometry rules: which fingers are extended → gesture name; `GestureStabilizer` debounces flicker |
| `motion.py` | Gestures made of movement over time (`SixSevenDetector`) |
| `detector.py` | Wraps YOLO: frame in, list of real `SceneObject`s out |
| `virtual.py` | Virtual objects (ball, cube, PNG sprites) and the scene that holds them |
| `objects.py` | `SceneObject`: the shared type for real and virtual objects |
| `grab.py` | Per-hand grab logic: grip detection, grab / hold / release |
| `actions.py` | What gestures and grabs do (empty for now) |

## Things to try next

- Add your own gestures: add a member to `Gesture` in `gestures.py`, record
  it, and train (the rules will just never produce it).
- Give released virtual objects physics (gravity, throwing with hand speed).
- Pass objects between hands, or stretch one with two hands.
- Use `pinch_ratio()` as a continuous slider (volume, brightness).
- Recognize your *specific* objects (not just "cup") by adding DINOv3
  features on top of YOLO boxes.
