"""How much memory does the robot actually need to know where it is?

Holds the environment fixed and varies only the *representation* stored per
view, then measures top-1 place-recognition accuracy against bytes per
observation. This is the experiment the whole architecture is built around:
it is what tells you whether the expensive representation is buying anything.

    python scripts/ablation.py --synthetic
    python scripts/ablation.py --rooms data/rooms      # data/rooms/<name>/*.npy

Frames under ``--rooms`` are labelled by their directory name. Each room's
views are split in half: the first half is the tour, the second is the revisit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pico.perception.detector import ColorBlobDetector  # noqa: E402
from pico.perception.embedder import TileEmbedder  # noqa: E402
from pico.perception.freespace import chroma, downsample  # noqa: E402


# ------------------------------------------------------------ representations

def raw_pixels(frame, size=(32, 24)):
    v = downsample(frame, *size).astype(np.float32).ravel() / 255.0
    return v / (np.linalg.norm(v) + 1e-6)


def colour_histogram(frame, bins=8):
    f = downsample(frame, 64, 48).astype(np.float32) / 255.0
    hist = np.concatenate([np.histogram(f[:, :, c], bins=bins, range=(0, 1))[0]
                           for c in range(3)]).astype(np.float32)
    return hist / (np.linalg.norm(hist) + 1e-6)


def spatial_colour(frame, tiles=4, bins=4):
    f = chroma(downsample(frame, 64, 64))
    step = 64 // tiles
    parts = []
    for ty in range(tiles):
        for tx in range(tiles):
            tile = f[ty * step:(ty + 1) * step, tx * step:(tx + 1) * step].reshape(-1, 3)
            parts.append(np.concatenate([np.histogram(tile[:, c], bins=bins, range=(0, 1))[0]
                                         for c in range(3)]))
    v = np.concatenate(parts).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-6)


def label_bag(detector, vocab):
    def encode(frame):
        v = np.zeros(len(vocab), np.float32)
        for det in detector.detect(frame):
            if det.label in vocab:
                v[vocab[det.label]] += 1.0
        return v / (np.linalg.norm(v) + 1e-6)
    return encode


# ------------------------------------------------------------------- datasets

def synthetic(rooms=8, views=12, seed=0):
    """Rooms built from a *shared* palette, differing only in arrangement.

    That sharing is the point. If every room contained a uniquely coloured
    object, "store the object labels" would score 100% and the experiment would
    say nothing. Real rooms are full of the same beige furniture in different
    places, so the interesting question is how much spatial layout a
    representation keeps.
    """
    palette = [(40, 40, 200), (40, 170, 60), (200, 150, 40)]   # every room has all three
    data = []
    for room in range(rooms):
        rng = np.random.default_rng(100 + room)
        base = np.full((240, 320, 3), 150, np.uint8)
        base[:60] = (95, 85, 80)
        for colour in palette:
            x, y = int(rng.integers(0, 240)), int(rng.integers(70, 150))
            w, h = int(rng.integers(50, 80)), int(rng.integers(50, 80))
            base[y:y + h, x:x + w] = colour
        jitter = np.random.default_rng(seed + room)
        for _ in range(views):
            shift = int(jitter.integers(-28, 29))
            gain = 0.82 + 0.36 * float(jitter.random())
            frame = np.roll(base, shift, axis=1).astype(np.float32) * gain
            frame += jitter.normal(0, 4, frame.shape)
            data.append((f"room{room}", frame.clip(0, 255).astype(np.uint8)))
    return data


def from_folders(root: Path):
    data = []
    for room_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(room_dir.iterdir()):
            if path.suffix == ".npy":
                data.append((room_dir.name, np.load(path)))
            elif path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                import cv2
                data.append((room_dir.name, cv2.imread(str(path))))
    if not data:
        raise SystemExit(f"no frames under {root} (expected {root}/<room>/*.npy)")
    return data


def split(data):
    """First half of each room is the tour, second half is the revisit."""
    tour, revisit = [], []
    for label in sorted({l for l, _ in data}):
        views = [f for l, f in data if l == label]
        half = max(1, len(views) // 2)
        tour += [(label, f) for f in views[:half]]
        revisit += [(label, f) for f in views[half:]]
    return tour, revisit


# ----------------------------------------------------------------- evaluation

def evaluate(encode, tour, revisit):
    bank = np.stack([encode(f) for _, f in tour])
    labels = [l for l, _ in tour]
    correct = 0
    for true_label, frame in revisit:
        sims = bank @ encode(frame)
        correct += labels[int(np.argmax(sims))] == true_label
    return correct / len(revisit), bank.shape[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rooms", type=Path, help="folder of <room>/*.npy frames")
    ap.add_argument("--synthetic", action="store_true", help="use generated rooms")
    ap.add_argument("--n-rooms", type=int, default=8)
    args = ap.parse_args()

    data = from_folders(args.rooms) if args.rooms else synthetic(rooms=args.n_rooms)
    tour, revisit = split(data)
    print(f"{len({l for l, _ in data})} places | {len(tour)} tour views | "
          f"{len(revisit)} revisit views\n")

    detector = ColorBlobDetector()
    vocab = {}
    for _, frame in tour:
        for det in detector.detect(frame):
            vocab.setdefault(det.label, len(vocab))

    candidates = [
        ("object labels only", label_bag(detector, vocab)),
        ("global colour histogram", colour_histogram),
        ("raw pixels 32x24", raw_pixels),
        ("spatial colour histogram", spatial_colour),
        ("tile embedding (numpy)", TileEmbedder().embed),
    ]
    try:
        from pico.perception.embedder import TorchEmbedder
        candidates.append(("mobilenet embedding", TorchEmbedder().embed))
    except Exception as exc:  # noqa: BLE001
        print(f"(skipping torch embedding: {exc.__class__.__name__})\n")

    print(f"{'representation':<26s} {'floats':>7s} {'bytes/view':>11s} {'top-1':>8s}")
    print("-" * 56)
    results = []
    for name, encode in candidates:
        acc, dim = evaluate(encode, tour, revisit)
        results.append((name, dim, acc))
        print(f"{name:<26s} {dim:>7d} {dim * 4:>11d} {acc:>7.1%}")

    best = max(results, key=lambda r: (r[2], -r[1]))
    print(f"\nbest accuracy per byte: {best[0]} ({best[2]:.1%} at {best[1] * 4} bytes/view)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
