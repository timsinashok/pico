"""End-to-end: the loop ticks, learns, listens, and drives — no hardware."""

import pytest

from pico.app.loop import Runtime
from pico.config import Config
from pico.hardware.robot import MockRobot
from pico.voice.stt import Listener


class Scripted(Listener):
    """Feeds one queued line per tick; None means nobody spoke."""

    def __init__(self, lines):
        self.lines = list(lines)

    def poll(self):
        return self.lines.pop(0) if self.lines else None


@pytest.fixture
def runtime(tmp_path):
    cfg = Config()
    cfg.camera.backend = "mock"
    cfg.robot.backend = "mock"
    cfg.perception.detector = "none"
    cfg.memory.db_path = str(tmp_path / "m.db")
    cfg.memory.min_gap_s = 0.0
    cfg.tick_hz = 1000.0

    def build(lines=()):
        rt = Runtime(cfg, listener=Scripted(lines), speak=lambda s: said.append(s))
        return rt

    said: list[str] = []
    build.said = said
    return build


def test_idle_runtime_does_not_move(runtime):
    rt = runtime()
    for _ in range(5):
        tick = rt.tick()
    assert not tick.command.moving
    rt.close()


def test_explore_drives_and_records_places(runtime):
    rt = runtime(["explore"])
    for _ in range(20):
        tick = rt.tick()
    assert tick.command.moving
    assert rt.memory.stats()["observations"] > 1
    assert rt.memory.stats()["places"] >= 1
    rt.close()


def test_stop_ends_movement(runtime):
    rt = runtime(["explore"] + [None] * 5 + ["stop"])
    for _ in range(10):
        tick = rt.tick()
    assert not tick.command.moving and rt.pilot.goal is None
    rt.close()


def test_quit_clears_the_running_flag(runtime):
    rt = runtime(["quit"])
    rt.running = True
    rt.tick()
    assert rt.running is False
    rt.close()


def test_no_learn_leaves_memory_empty(runtime):
    rt = runtime(["explore"])
    rt.learn = False
    for _ in range(10):
        rt.tick()
    assert rt.memory.stats()["observations"] == 0
    rt.close()


def test_a_second_pass_recognises_the_first(runtime):
    rt = runtime(["explore"])
    for _ in range(15):
        rt.tick()
    seen = [rt.tick().recognised for _ in range(10)]
    assert any(seen), "the robot should recognise the desk it just drove across"
    rt.close()


def test_run_honours_the_tick_limit_and_closes_cleanly(runtime):
    rt = runtime(["explore"])
    rt.run(ticks=12)
    assert rt.n == 12
    assert isinstance(rt.robot, MockRobot) and rt.robot.motors == (0.0, 0.0)
