import numpy as np

from pico.config import PerceptionConfig
from pico.perception import freespace as fs


def test_clear_desk_is_fully_drivable(desk):
    r = fs.estimate(desk())
    assert r.ahead > 0.6 and r.confidence == 1.0 and r.nose_clear


def test_obstacle_reduces_clearance_ahead(desk):
    clear = fs.estimate(desk()).ahead
    blocked = fs.estimate(desk(block=(90, 120, 230, 190))).ahead
    assert blocked < clear * 0.6


def test_obstacle_on_one_side_biases_the_other_way(desk):
    left_blocked = fs.estimate(desk(block=(0, 110, 110, 200)))
    assert left_blocked.bias() > 0.1          # more room on the right
    right_blocked = fs.estimate(desk(block=(210, 110, 320, 200)))
    assert right_blocked.bias() < -0.1


def test_desk_edge_reads_as_not_drivable(desk):
    """The void past the lip is a different colour, so it is simply not floor."""
    assert fs.estimate(desk(void_from=150)).ahead < 0.55


def test_floor_model_rejects_an_obstacle_at_the_nose(desk):
    """The killer failure mode: a book against the bumper becoming the floor."""
    model = fs.FloorModel()
    for _ in range(4):
        fs.estimate(desk(), model=model)
    r = fs.estimate(desk(block=(90, 120, 230, 240)), model=model)
    assert not r.nose_clear
    assert r.ahead < 0.05


def test_chroma_is_mostly_illumination_invariant(desk):
    bright = desk().astype(np.float32) * 1.25
    a = fs.chroma(desk())[:, :, :2]
    b = fs.chroma(bright.clip(0, 255).astype(np.uint8))[:, :, :2]
    assert np.abs(a - b).max() < 0.02


def test_downsample_keeps_shape_and_dtype(desk):
    small = fs.downsample(desk(), 64, 48)
    assert small.shape == (48, 64, 3) and small.dtype == np.uint8


def test_ascii_render_is_a_rectangle(desk):
    rows = fs.estimate(desk(), PerceptionConfig()).ascii().splitlines()
    assert len({len(r) for r in rows}) == 1
