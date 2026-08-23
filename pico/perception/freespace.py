"""Where can I drive? — free-space estimation with no model and no depth sensor.

The trick for a desk robot: the patch of surface immediately in front of the
wheels is, by definition, drivable. Learn its colour statistics every frame,
then flood the image with the question "does this pixel look like that?".
Anything that answers no is either an obstacle *or the edge of the desk*, and
the robot should avoid both for exactly the same reason.

Pure numpy at 64x48, so it costs well under a millisecond and leaves the GPU
free for the detector/embedder layers above it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pico.config import PerceptionConfig

EPS = 1e-6


class FloorModel:
    """Running colour statistics of the surface the robot drives on.

    A single-frame reference patch has one nasty failure: park the robot's nose
    against a book and the book *becomes* the floor model, inverting the whole
    estimate. So the model only absorbs a new patch when it broadly agrees with
    what the robot has been driving on; a sudden disagreement means something
    got in the way, which is exactly the thing we want reported.
    """

    def __init__(self, alpha: float = 0.15, accept: float = 2.5):
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.alpha = alpha
        self.accept = accept

    def update(self, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """``ref`` is (N, 3) chroma pixels from the strip in front of the wheels."""
        mu_c = np.median(ref, axis=0)
        sigma_c = np.maximum(ref.std(axis=0), 0.012)

        if self.mu is None:
            self.mu, self.sigma = mu_c, sigma_c
            return self.mu, self.sigma, True

        shift = float(np.mean(np.abs(mu_c - self.mu) / self.sigma))
        if shift < self.accept:
            self.mu = (1 - self.alpha) * self.mu + self.alpha * mu_c
            self.sigma = np.maximum((1 - self.alpha) * self.sigma + self.alpha * sigma_c, 0.012)
            return self.mu, self.sigma, True
        return self.mu, self.sigma, False       # something is under our nose

    def reset(self) -> None:
        self.mu = self.sigma = None


@dataclass
class FreeSpace:
    """Per-column drivable depth, plus the mask it came from."""

    free: np.ndarray        # (W,) float 0..1, drivable fraction upward from the bottom
    floor: np.ndarray       # (H, W) bool, surface-like pixels
    confidence: float       # agreement between the patch under the nose and the model
    nose_clear: bool = True # False when something is sitting right in front

    def sectors(self, n: int = 3, pct: float = 30.0) -> np.ndarray:
        """Split the column profile into n sectors, robust-min within each.

        A percentile rather than a mean, so a table-leg-thin obstacle still
        registers instead of being averaged into oblivion.
        """
        chunks = np.array_split(self.free, n)
        return np.array([float(np.percentile(c, pct)) for c in chunks])

    @property
    def left(self) -> float:
        return float(self.sectors()[0])

    @property
    def centre(self) -> float:
        return float(self.sectors()[1])

    @property
    def right(self) -> float:
        return float(self.sectors()[2])

    @property
    def ahead(self) -> float:
        """Clearance straight in front — the number the controller cares about."""
        return self.centre

    def bias(self) -> float:
        """-1 = more room to the left, +1 = more room to the right."""
        l, _, r = self.sectors()
        total = l + r
        return 0.0 if total < EPS else float((r - l) / total)

    def ascii(self, height: int = 6) -> str:
        """A quick terminal view of the drivable corridor."""
        cols = np.array_split(self.free, 24)
        vals = [float(np.mean(c)) for c in cols]
        rows = []
        for row in range(height, 0, -1):
            thresh = row / height
            rows.append("".join("#" if v >= thresh else " " for v in vals))
        rows.append("-" * len(vals))
        return "\n".join("|" + r + "|" for r in rows)


def chroma(frame: np.ndarray) -> np.ndarray:
    """BGR uint8 -> (b/s, g/s, intensity) float32; mostly illumination-invariant."""
    f = frame.astype(np.float32)
    s = f.sum(axis=2, keepdims=True) + EPS
    rg = f[:, :, :2] / s
    intensity = s / (3.0 * 255.0)
    return np.concatenate([rg, intensity], axis=2)


def downsample(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    """Nearest-neighbour resize. No OpenCV dependency, no interpolation cost."""
    src_h, src_w = frame.shape[:2]
    if (src_h, src_w) == (h, w):
        return frame
    ys = (np.arange(h) * (src_h / h)).astype(np.intp)
    xs = (np.arange(w) * (src_w / w)).astype(np.intp)
    return frame[ys][:, xs]


def estimate(frame: np.ndarray, cfg: PerceptionConfig | None = None,
             model: FloorModel | None = None) -> FreeSpace:
    """Per-column drivable depth. Pass a persistent ``model`` when running live."""
    cfg = cfg or PerceptionConfig()
    small = downsample(frame, cfg.grid_w, cfg.grid_h)
    feat = chroma(small)
    h, w, _ = feat.shape

    # Reference: the strip of surface the robot is about to roll over.
    r0 = int(h * (1.0 - cfg.ref_rows))
    c0 = int(w * (0.5 - cfg.ref_cols / 2))
    c1 = int(w * (0.5 + cfg.ref_cols / 2))
    ref = feat[r0:, c0:c1].reshape(-1, 3)

    mu, sigma, nose_clear = (model or FloorModel()).update(ref)

    dist = np.sqrt((((feat - mu) / sigma) ** 2).sum(axis=2))
    floor = dist < cfg.floor_tol

    ref_dist = np.sqrt((((ref - mu) / sigma) ** 2).sum(axis=1))
    confidence = float((ref_dist < cfg.floor_tol).mean())

    # Drivable depth per column: consecutive floor pixels upward from the bottom.
    run = np.minimum.accumulate(floor[::-1], axis=0)
    free = run.sum(axis=0) / float(h)

    return FreeSpace(free=free.astype(np.float32), floor=floor,
                     confidence=confidence, nose_clear=nose_clear)
