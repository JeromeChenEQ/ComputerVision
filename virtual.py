"""Virtual (AR) objects drawn on top of the webcam image.

Three kinds:
  Ball, Cube   simple shapes drawn with OpenCV
  Sprite       any PNG you put in assets/ (transparent background works best)

Each object knows its own position, so no detection is needed for it. The
scene converts them to SceneObjects for the grab logic.

Depth: every object sits at a distance from the camera (depth_cm). Its
on-screen size follows from that, like a real object: twice as close looks
twice as big. When drawing, any pixel where something real (your hand, from
the occluder map in depth.py) is closer than the object is left showing the
camera image, so your hand can pass in front of or behind objects.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from objects import SceneObject

ASSETS_DIR = Path(__file__).parent / "assets"

REF_DEPTH_CM = 50.0       # an object's base size is how big it looks at this distance
DEFAULT_DEPTH_CM = 50.0   # where new objects appear if no hand is visible
MIN_DEPTH_CM, MAX_DEPTH_CM = 20.0, 250.0


class VirtualObject:
    def __init__(self, label: str, center: tuple[float, float], size: float,
                 depth_cm: float = DEFAULT_DEPTH_CM):
        self.label = label
        self.center = np.array(center, dtype=np.float32)
        self.base_size = size     # pixels, at REF_DEPTH_CM
        self.depth_cm = depth_cm
        self.held_by: str | None = None  # "Left" / "Right" while grabbed

    @property
    def size(self) -> float:
        """Size on screen right now, in pixels."""
        return self.base_size * REF_DEPTH_CM / self.depth_cm

    def set_depth(self, depth_cm: float) -> None:
        self.depth_cm = float(np.clip(depth_cm, MIN_DEPTH_CM, MAX_DEPTH_CM))

    @property
    def box(self) -> np.ndarray:
        half = self.size / 2
        x, y = self.center
        return np.array([x - half, y - half, x + half, y + half], dtype=np.float32)

    def to_scene_object(self) -> SceneObject:
        return SceneObject(self.label, self.box, "virtual", 1.0, virtual=self,
                           depth_cm=self.depth_cm)

    def draw(self, frame: np.ndarray, occluder: np.ndarray | None = None) -> None:
        """Paint onto `frame`, hidden wherever `occluder` is closer than us."""
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = self.box
        x1, y1 = max(int(x1) - 2, 0), max(int(y1) - 2, 0)
        x2, y2 = min(int(x2) + 3, W), min(int(y2) + 3, H)
        if x1 >= x2 or y1 >= y2:
            return  # off screen
        patch = frame[y1:y2, x1:x2]
        layer = patch.copy()
        mask = np.zeros(patch.shape[:2], np.uint8)
        # Subclasses draw the object into `layer` and its shape into `mask`,
        # in coordinates relative to the patch's top-left corner.
        self._paint(layer, mask, np.array([x1, y1], dtype=np.float32))

        alpha = mask.astype(np.float32) / 255.0
        if occluder is not None:
            alpha[occluder[y1:y2, x1:x2] < self.depth_cm] = 0.0
        alpha = alpha[..., None]
        patch[:] = (alpha * layer + (1 - alpha) * patch).astype(np.uint8)

    def _paint(self, layer: np.ndarray, mask: np.ndarray, origin: np.ndarray) -> None:
        raise NotImplementedError


class Ball(VirtualObject):
    def __init__(self, center, size=90, color=(40, 90, 230), **kw):
        super().__init__("ball", center, size, **kw)
        self.color = color

    def _paint(self, layer, mask, origin):
        c = tuple(int(v) for v in self.center - origin)
        r = max(int(self.size / 2), 1)
        cv2.circle(layer, c, r, self.color, -1, cv2.LINE_AA)
        cv2.circle(mask, c, r, 255, -1, cv2.LINE_AA)
        # Small light spot up and to the left makes it look round.
        cv2.circle(layer, (c[0] - r // 3, c[1] - r // 3), max(r // 4, 1), (255, 255, 255), -1, cv2.LINE_AA)


class Cube(VirtualObject):
    def __init__(self, center, size=100, color=(60, 180, 60), **kw):
        super().__init__("cube", center, size, **kw)
        self.color = np.array(color, dtype=np.float32)

    def _paint(self, layer, mask, origin):
        # A fake-3D cube: front square plus a top and side face, shaded darker.
        x1, y1, x2, y2 = self.box - np.tile(origin, 2)
        d = self.size * 0.25  # depth offset
        s = self.size - d     # front face size
        front = np.array([[x1, y1 + d], [x1 + s, y1 + d], [x1 + s, y2], [x1, y2]])
        top = np.array([[x1, y1 + d], [x1 + d, y1], [x2, y1], [x1 + s, y1 + d]])
        side = np.array([[x1 + s, y1 + d], [x2, y1], [x2, y2 - d], [x1 + s, y2]])
        for face, shade in ((top, 1.0), (side, 0.6), (front, 0.8)):
            pts = [face.astype(np.int32)]
            cv2.fillPoly(layer, pts, tuple(int(v) for v in self.color * shade), cv2.LINE_AA)
            cv2.polylines(layer, pts, True, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.fillPoly(mask, pts, 255, cv2.LINE_AA)


class Sprite(VirtualObject):
    def __init__(self, label: str, image_bgra: np.ndarray, center, size=130, **kw):
        super().__init__(label, center, size, **kw)
        self.image = image_bgra
        self._cache: tuple[int, np.ndarray] | None = None  # (size, resized image)

    def _scaled(self) -> np.ndarray:
        """The image resized so its longest side equals the current size."""
        target = max(1, int(self.size))
        if self._cache is None or self._cache[0] != target:
            h, w = self.image.shape[:2]
            scale = target / max(h, w)
            resized = cv2.resize(self.image, (max(1, int(w * scale)), max(1, int(h * scale))),
                                 interpolation=cv2.INTER_AREA)
            self._cache = (target, resized)
        return self._cache[1]

    @property
    def box(self) -> np.ndarray:
        h, w = self._scaled().shape[:2]
        x, y = self.center
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=np.float32)

    def _paint(self, layer, mask, origin):
        img = self._scaled()
        H, W = layer.shape[:2]
        h, w = img.shape[:2]
        x, y = (self.box[:2] - origin).astype(int)
        lx1, ly1, lx2, ly2 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if lx1 >= lx2 or ly1 >= ly2:
            return
        crop = img[ly1 - y:ly2 - y, lx1 - x:lx2 - x]
        layer[ly1:ly2, lx1:lx2] = crop[:, :, :3]
        mask[ly1:ly2, lx1:lx2] = crop[:, :, 3]


def load_sprites(folder: Path = ASSETS_DIR) -> list[tuple[str, np.ndarray]]:
    """All PNGs in `folder` as (name, BGRA image). Name = file name without .png."""
    sprites = []
    for path in sorted(folder.glob("*.png")):
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Skipping unreadable image: {path}")
            continue
        if img.ndim == 2:  # grayscale
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:  # no transparency: make it fully opaque
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        sprites.append((path.stem, img))
    return sprites


class VirtualScene:
    def __init__(self, assets_dir: Path = ASSETS_DIR):
        self.objects: list[VirtualObject] = []
        self.sprites = load_sprites(assets_dir)
        self._next_sprite = 0

    def reset(self, width: int, height: int) -> None:
        """Default layout: a ball, a cube and one of each PNG, along the bottom."""
        self.objects.clear()
        kinds = ["ball", "cube"] + ["sprite"] * len(self.sprites)
        self._next_sprite = 0
        for i, kind in enumerate(kinds):
            x = width * (i + 1) / (len(kinds) + 1)
            self.spawn(kind, (x, height * 0.75))

    def spawn(self, kind: str, center: tuple[float, float] | None = None,
              frame_size: tuple[int, int] | None = None,
              depth_cm: float = DEFAULT_DEPTH_CM) -> None:
        if center is None:  # random spot, away from the edges
            w, h = frame_size or (640, 480)
            center = (random.uniform(0.2, 0.8) * w, random.uniform(0.3, 0.8) * h)
        depth_cm = float(np.clip(depth_cm, MIN_DEPTH_CM, MAX_DEPTH_CM))
        if kind == "ball":
            self.objects.append(Ball(center, depth_cm=depth_cm))
        elif kind == "cube":
            self.objects.append(Cube(center, depth_cm=depth_cm))
        elif kind == "sprite":
            if not self.sprites:
                print("No PNGs in assets/ to spawn.")
                return
            name, image = self.sprites[self._next_sprite % len(self.sprites)]
            self._next_sprite += 1
            self.objects.append(Sprite(name, image, center, depth_cm=depth_cm))

    def draw(self, frame: np.ndarray, occluder: np.ndarray | None = None,
             per_object: dict[VirtualObject, np.ndarray | None] | None = None) -> None:
        """`per_object` overrides the occluder for specific objects, e.g. so
        the hand holding an object doesn't hide it."""
        per_object = per_object or {}
        # Farthest first, so nearer objects are drawn over farther ones.
        for obj in sorted(self.objects, key=lambda o: -o.depth_cm):
            obj.draw(frame, per_object.get(obj, occluder) if obj in per_object else occluder)

    def as_scene_objects(self) -> list[SceneObject]:
        return [obj.to_scene_object() for obj in self.objects]
