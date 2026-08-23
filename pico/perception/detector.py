"""What is in front of me? — object detection with a zero-dependency fallback.

``YoloDetector`` gives real class labels when ultralytics/torch is available
(that is the one to run on the Jetson). ``ColorBlobDetector`` needs nothing but
numpy: it finds saturated colour regions and names them by hue, which is enough
to make "drive to the red cup" work on a controlled desk from day one.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from pico.perception.freespace import downsample

log = logging.getLogger("pico.detect")

# Hue centres in degrees -> colour name.
HUES = [(0, "red"), (25, "orange"), (55, "yellow"), (100, "green"),
        (180, "cyan"), (225, "blue"), (280, "purple"), (320, "pink"), (360, "red")]


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]   # x0, y0, x1, y1 in 0..1 image coords

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2.0

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2.0

    @property
    def area(self) -> float:
        return max(self.box[2] - self.box[0], 0.0) * max(self.box[3] - self.box[1], 0.0)

    @property
    def bearing(self) -> float:
        """-1 (hard left) .. +1 (hard right) from the image centre."""
        return (self.cx - 0.5) * 2.0

    def to_dict(self) -> dict:
        return {"label": self.label, "confidence": round(self.confidence, 3),
                "box": [round(v, 3) for v in self.box]}


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class NullDetector(Detector):
    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


class ColorBlobDetector(Detector):
    def __init__(self, grid: tuple[int, int] = (64, 48), min_sat: float = 0.28,
                 min_area: int = 12):
        self.gw, self.gh = grid
        self.min_sat = min_sat
        self.min_area = min_area

    def detect(self, frame: np.ndarray) -> list[Detection]:
        small = downsample(frame, self.gw, self.gh).astype(np.float32) / 255.0
        b, g, r = small[:, :, 0], small[:, :, 1], small[:, :, 2]
        mx, mn = small.max(2), small.min(2)
        sat = (mx - mn) / (mx + 1e-6)
        mask = (sat > self.min_sat) & (mx > 0.12)

        hue = _hue(r, g, b, mx, mx - mn)
        names = np.array([_name(h) for h in hue.ravel()]).reshape(hue.shape)

        out: list[Detection] = []
        for colour in set(names[mask].tolist()):
            sub = mask & (names == colour)
            for comp in _components(sub, self.min_area):
                ys, xs = comp
                out.append(Detection(
                    label=f"{colour} object",
                    confidence=float(min(1.0, len(ys) / (self.gw * self.gh * 0.15))),
                    box=(xs.min() / self.gw, ys.min() / self.gh,
                         (xs.max() + 1) / self.gw, (ys.max() + 1) / self.gh)))
        out.sort(key=lambda d: d.area, reverse=True)
        return out[:8]


class YoloDetector(Detector):
    def __init__(self, model: str = "yolov8n.pt", conf: float = 0.35):
        from ultralytics import YOLO  # noqa: PLC0415

        self.model = YOLO(model)
        self.conf = conf

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        res = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        out = []
        for box in res.boxes:
            x0, y0, x1, y1 = (float(v) for v in box.xyxy[0])
            out.append(Detection(label=res.names[int(box.cls)], confidence=float(box.conf),
                                 box=(x0 / w, y0 / h, x1 / w, y1 / h)))
        return out


def _hue(r, g, b, mx, span):
    span = np.where(span < 1e-6, 1e-6, span)
    h = np.where(mx == r, ((g - b) / span) % 6,
                 np.where(mx == g, (b - r) / span + 2, (r - g) / span + 4))
    return (h * 60.0) % 360.0


def _name(h: float) -> str:
    return min(HUES, key=lambda hn: abs(hn[0] - h))[1]


def _components(mask: np.ndarray, min_area: int):
    """4-connected components via flood fill. Fine at 64x48; no scipy needed."""
    seen = np.zeros_like(mask, bool)
    h, w = mask.shape
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            stack, ys, xs = [(sy, sx)], [], []
            seen[sy, sx] = True
            while stack:
                y, x = stack.pop()
                ys.append(y)
                xs.append(x)
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(ys) >= min_area:
                yield np.array(ys), np.array(xs)


def make_detector(kind: str = "auto", model: str = "yolov8n.pt") -> Detector:
    if kind == "none":
        return NullDetector()
    if kind in ("auto", "yolo"):
        try:
            det = YoloDetector(model)
            log.info("detector: yolo (%s)", model)
            return det
        except Exception as exc:  # noqa: BLE001
            if kind == "yolo":
                raise
            log.info("ultralytics unavailable (%s); using ColorBlobDetector",
                     exc.__class__.__name__)
    return ColorBlobDetector()
