"""One frame in, one structured observation out — the only thing memory stores."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from pico.config import PerceptionConfig
from pico.perception import freespace as fs
from pico.perception.detector import Detection, Detector, make_detector
from pico.perception.embedder import Embedder, make_embedder


STOPWORDS = {"the", "a", "an", "my", "to", "at", "object", "thing", "please", "go"}


def _tokens(text: str) -> set[str]:
    words = "".join(c if c.isalnum() else " " for c in text.lower()).split()
    return {w for w in words if w not in STOPWORDS} or set(words)


@dataclass
class Observation:
    ts: float
    embedding: np.ndarray
    objects: list[Detection] = field(default_factory=list)
    ahead: float = 1.0
    left: float = 1.0
    right: float = 1.0
    bias: float = 0.0
    floor_conf: float = 1.0
    nose_clear: bool = True
    pose: tuple[float, float, float] | None = None
    place_id: int | None = None
    place_name: str | None = None

    @property
    def labels(self) -> list[str]:
        return sorted({o.label for o in self.objects})

    def find(self, target: str) -> Detection | None:
        """Best detection matching a spoken target, by word overlap then size.

        Loose on purpose: with the colour fallback the robot only knows "red
        object", and the human says "the red cup".
        """
        want = _tokens(target)
        scored = []
        for o in self.objects:
            overlap = len(want & _tokens(o.label))
            if overlap:
                scored.append((overlap, o.area, o))
        if not scored:
            return None
        return max(scored, key=lambda t: (t[0], t[1]))[2]

    def summary(self) -> str:
        objs = ", ".join(self.labels) or "nothing recognised"
        return (f"ahead {self.ahead:.2f} | L {self.left:.2f} R {self.right:.2f} | {objs}")

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "objects": [o.to_dict() for o in self.objects],
            "free": {"ahead": round(self.ahead, 3), "left": round(self.left, 3),
                     "right": round(self.right, 3), "bias": round(self.bias, 3),
                     "floor_conf": round(self.floor_conf, 3),
                     "nose_clear": self.nose_clear},
            "pose": None if self.pose is None else [round(v, 3) for v in self.pose],
            "place_id": self.place_id,
            "place_name": self.place_name,
        }


class Perception:
    """Free-space every frame; detection every Nth (it is the expensive one)."""

    def __init__(self, cfg: PerceptionConfig | None = None,
                 detector: Detector | None = None, embedder: Embedder | None = None,
                 detect_every: int = 3):
        self.cfg = cfg or PerceptionConfig()
        self.detector = detector or make_detector(self.cfg.detector, self.cfg.yolo_model)
        self.embedder = embedder or make_embedder()
        self.detect_every = detect_every
        self._n = 0
        self._objects: list[Detection] = []
        self.floor_model = fs.FloorModel()
        self.last_free: fs.FreeSpace | None = None

    def observe(self, frame: np.ndarray, pose=None) -> Observation:
        free = fs.estimate(frame, self.cfg, self.floor_model)
        self.last_free = free
        if self._n % self.detect_every == 0:
            self._objects = self.detector.detect(frame)
        self._n += 1

        l, c, r = free.sectors()
        return Observation(
            ts=time.time(),
            embedding=self.embedder.embed(frame),
            objects=list(self._objects),
            ahead=float(c), left=float(l), right=float(r),
            bias=free.bias(), floor_conf=free.confidence, nose_clear=free.nose_clear,
            pose=pose,
        )
