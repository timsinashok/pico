"""Frame sources: CSI (JetBot), USB webcam, a folder of images, or synthetic.

Every source yields BGR uint8 arrays of shape (H, W, 3). OpenCV is only needed
for the live sources; folder/mock work with numpy alone.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from pico.config import CameraConfig

log = logging.getLogger("pico.camera")


class Camera(ABC):
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Latest frame as BGR uint8, or None if the source is exhausted."""

    def close(self) -> None:
        pass

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def frames(self, limit: int | None = None):
        n = 0
        while limit is None or n < limit:
            frame = self.read()
            if frame is None:
                return
            yield frame
            n += 1


class OpenCVCamera(Camera):
    """USB webcam, or any pipeline OpenCV can open."""

    def __init__(self, cfg: CameraConfig, source=None):
        super().__init__(cfg)
        import cv2  # noqa: PLC0415

        self._cv2 = cv2
        src = cfg.index if source is None else source
        self._cap = cv2.VideoCapture(src) if isinstance(src, int) else cv2.VideoCapture(src, cv2.CAP_GSTREAMER)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera source {src!r}")
        if isinstance(src, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self) -> None:
        self._cap.release()


class CSICamera(OpenCVCamera):
    """JetBot's IMX219 over the Jetson ISP."""

    def __init__(self, cfg: CameraConfig):
        pipeline = (
            f"nvarguscamerasrc sensor-id=0 ! "
            f"video/x-raw(memory:NVMM), width=1280, height=720, framerate={cfg.fps}/1 ! "
            f"nvvidconv flip-method={cfg.flip} ! "
            f"video/x-raw, width={cfg.width}, height={cfg.height}, format=BGRx ! "
            f"videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1"
        )
        super().__init__(cfg, source=pipeline)


class FolderCamera(Camera):
    """Replay a recorded run. Invaluable for tuning perception off-robot."""

    def __init__(self, cfg: CameraConfig, folder: str | None = None, loop: bool = False):
        super().__init__(cfg)
        root = Path(folder or cfg.folder)
        self.paths = sorted(p for p in root.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".npy"})
        if not self.paths:
            raise RuntimeError(f"no frames in {root}")
        self.loop = loop
        self._i = 0

    def read(self) -> np.ndarray | None:
        if self._i >= len(self.paths):
            if not self.loop:
                return None
            self._i = 0
        path = self.paths[self._i]
        self._i += 1
        if path.suffix == ".npy":
            return np.load(path)
        import cv2  # noqa: PLC0415

        return cv2.imread(str(path))


class MockCamera(Camera):
    """A synthetic desk: pale surface, a coloured block that grows as you close in.

    Deterministic, so tests and demos behave the same everywhere.
    """

    def __init__(self, cfg: CameraConfig, seed: int = 0):
        super().__init__(cfg)
        self.rng = np.random.default_rng(seed)
        self.t = 0

    def read(self) -> np.ndarray | None:
        h, w = self.cfg.height, self.cfg.width
        frame = np.empty((h, w, 3), np.uint8)
        frame[:, :] = (150, 150, 155)                     # desk surface
        frame[: int(h * 0.35)] = (95, 80, 70)             # wall / far background
        frame += self.rng.integers(-4, 5, frame.shape, dtype=np.int16).astype(np.uint8)

        phase = (self.t % 60) / 60.0
        size = int(20 + 60 * phase)                        # object approaching
        cx = int(w * (0.5 + 0.25 * np.sin(self.t / 9.0)))
        y1 = int(h * 0.55)
        frame[max(y1 - size, 0):y1 + size // 3, max(cx - size // 2, 0):cx + size // 2] = (40, 40, 200)
        self.t += 1
        time.sleep(0.01)
        return frame


def make_camera(cfg: CameraConfig, **kw) -> Camera:
    backend = cfg.backend
    if backend == "csi":
        return CSICamera(cfg)
    if backend == "webcam":
        return OpenCVCamera(cfg)
    if backend == "folder":
        return FolderCamera(cfg, **kw)
    if backend == "mock":
        return MockCamera(cfg)
    for factory in (CSICamera, OpenCVCamera):
        try:
            cam = factory(cfg)
            log.info("camera: %s", factory.__name__)
            return cam
        except Exception as exc:  # noqa: BLE001
            log.debug("%s unavailable: %s", factory.__name__, exc)
    log.info("no live camera; using MockCamera")
    return MockCamera(cfg)
