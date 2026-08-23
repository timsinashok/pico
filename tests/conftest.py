import numpy as np
import pytest


@pytest.fixture
def desk():
    """Factory for synthetic desk views: uniform surface, optional obstacle."""

    def make(block=None, void_from=None, seed=None):
        img = np.full((240, 320, 3), 150, np.uint8)
        img[:60] = (95, 85, 80)
        if void_from:
            img[:void_from] = (18, 18, 20)
        if block:
            x0, y0, x1, y1 = block
            img[y0:y1, x0:x1] = (30, 30, 180)
        if seed is not None:
            rng = np.random.default_rng(seed)
            for _ in range(4):
                x, y = int(rng.integers(0, 250)), int(rng.integers(80, 150))
                w, h = int(rng.integers(40, 80)), int(rng.integers(40, 80))
                img[y:y + h, x:x + w] = rng.integers(0, 255, 3)
        return img

    return make
