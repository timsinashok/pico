"""Turn a view into a fingerprint, so "have I been here?" becomes a dot product.

Two interchangeable backends behind one interface:

* ``TileEmbedder``  - pure numpy, ~200 floats: per-tile colour statistics plus a
  gradient-orientation histogram. Cheap enough to run every frame on a Nano and
  surprisingly strong in a fixed indoor scene, because it keeps *where* in the
  frame each colour and edge direction was.
* ``TorchEmbedder`` - a pretrained CNN/DINO/CLIP trunk when torch is installed.
  Better under lighting and viewpoint change; costs a lot more per frame.

Swap freely: both return L2-normalised float32 vectors, so cosine similarity is
just ``a @ b``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

from pico.perception.freespace import chroma, downsample

log = logging.getLogger("pico.embed")


class Embedder(ABC):
    dim: int

    @abstractmethod
    def embed(self, frame: np.ndarray) -> np.ndarray: ...

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))


class TileEmbedder(Embedder):
    def __init__(self, tiles: int = 4, orient_bins: int = 8, size: int = 64):
        self.tiles = tiles
        self.orient_bins = orient_bins
        self.size = size
        self.dim = tiles * tiles * (6 + orient_bins)

    def embed(self, frame: np.ndarray) -> np.ndarray:
        small = downsample(frame, self.size, self.size)
        feat = chroma(small)                              # (S, S, 3)
        grey = feat[:, :, 2]

        gy, gx = np.gradient(grey)
        mag = np.hypot(gx, gy)
        ang = np.arctan2(gy, gx) % np.pi                  # orientation, not direction
        bins = np.minimum((ang / np.pi * self.orient_bins).astype(np.intp),
                          self.orient_bins - 1)

        # Contrast-normalise against the whole frame. Without this, every tile
        # carries the same "beige desk" offset, every descriptor points the same
        # way, and cosine similarity saturates near 1.0 for unrelated views.
        flat = feat.reshape(-1, 3)
        g_mu, g_sd = flat.mean(0), flat.std(0) + 1e-3
        g_hist = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=self.orient_bins)
        g_hist = g_hist / (g_hist.sum() + 1e-6)

        step = self.size // self.tiles
        parts = []
        for ty in range(self.tiles):
            for tx in range(self.tiles):
                sl = (slice(ty * step, (ty + 1) * step), slice(tx * step, (tx + 1) * step))
                tile = feat[sl].reshape(-1, 3)
                hist = np.bincount(bins[sl].ravel(), weights=mag[sl].ravel(),
                                   minlength=self.orient_bins)
                hist = hist / (hist.sum() + 1e-6)
                parts.append(np.concatenate([(tile.mean(0) - g_mu) / g_sd,
                                             tile.std(0) / g_sd,
                                             hist - g_hist]))

        vec = np.concatenate(parts).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-6)


class TorchEmbedder(Embedder):
    """Pretrained trunk (default: mobilenet_v3_small features, 576-d)."""

    def __init__(self, model: str = "mobilenet_v3_small", size: int = 224):
        import torch  # noqa: PLC0415
        import torchvision  # noqa: PLC0415

        self.torch = torch
        self.size = size
        net = getattr(torchvision.models, model)(weights="DEFAULT")
        self.net = torch.nn.Sequential(net.features, torch.nn.AdaptiveAvgPool2d(1),
                                       torch.nn.Flatten()).eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net.to(self.device)
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        with torch.no_grad():
            self.dim = int(self.net(torch.zeros(1, 3, size, size, device=self.device)).shape[1])

    def embed(self, frame: np.ndarray) -> np.ndarray:
        rgb = downsample(frame, self.size, self.size)[:, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - self.mean) / self.std
        t = self.torch.from_numpy(rgb.transpose(2, 0, 1)[None].copy()).to(self.device)
        with self.torch.no_grad():
            vec = self.net(t).cpu().numpy()[0].astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-6)


def make_embedder(kind: str = "auto") -> Embedder:
    if kind in ("auto", "torch"):
        try:
            emb = TorchEmbedder()
            log.info("embedder: torch (%d-d)", emb.dim)
            return emb
        except Exception as exc:  # noqa: BLE001
            if kind == "torch":
                raise
            log.info("torch unavailable (%s); using TileEmbedder", exc.__class__.__name__)
    return TileEmbedder()
