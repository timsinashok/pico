"""Central configuration.

Everything tunable lives here so the same code runs on a laptop (mock/webcam)
and on the JetBot without edits. Override from JSON: ``pico --config my.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path


@dataclass
class CameraConfig:
    backend: str = "auto"          # auto | csi | webcam | folder | mock
    index: int = 0                 # webcam index
    folder: str = "data/frames"    # for backend=folder
    width: int = 320
    height: int = 240
    fps: int = 21
    flip: int = 0                  # CSI sensor orientation (0..3)


@dataclass
class RobotConfig:
    backend: str = "auto"          # auto | jetbot | mock
    max_speed: float = 0.35        # desk driving is slow driving
    turn_speed: float = 0.30
    left_trim: float = 1.0         # per-motor gain, fixes veering
    right_trim: float = 1.0


@dataclass
class PerceptionConfig:
    grid_w: int = 64               # working resolution for free-space
    grid_h: int = 48
    floor_tol: float = 3.2         # how far a pixel may stray from the floor model
    ref_rows: float = 0.14         # bottom fraction sampled as "surface I'm on"
    ref_cols: float = 0.50         # centre fraction of that strip
    min_free: float = 0.30         # column is drivable above this free fraction
    detector: str = "auto"         # auto | yolo | color | none
    yolo_model: str = "yolov8n.pt"


@dataclass
class MemoryConfig:
    db_path: str = "data/pico.db"
    same_place: float = 0.90       # cosine sim above which two views are one place
    recognised: float = 0.86       # sim above which we claim "I've been here"
    min_gap_s: float = 0.8         # min seconds between stored observations


@dataclass
class VoiceConfig:
    backend: str = "auto"          # auto | whisper | text | none
    model: str = "base.en"
    device: int | None = None
    energy: float = 0.02           # mic gate
    llm_intent: bool = False       # use Claude to parse fuzzy commands
    llm_model: str = "claude-opus-5"


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    tick_hz: float = 10.0

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if not path:
            return cfg
        raw = json.loads(Path(path).read_text())
        for f in fields(cls):
            if f.name not in raw:
                continue
            section = getattr(cfg, f.name)
            if hasattr(section, "__dataclass_fields__"):
                for k, v in raw[f.name].items():
                    setattr(section, k, v)
            else:
                setattr(cfg, f.name, raw[f.name])
        return cfg

    def dump(self) -> dict:
        return asdict(self)
