import numpy as np
import pytest

from pico.config import MemoryConfig, PerceptionConfig, RobotConfig
from pico.control.avoid import Avoider
from pico.control.pilot import Pilot
from pico.hardware.robot import MockRobot
from pico.memory.store import PlaceMemory
from pico.perception.detector import Detection
from pico.perception.scene import Observation
from pico.voice.intent import RuleIntentParser


def obs(ahead=1.0, left=1.0, right=1.0, nose=True, objects=(), conf=1.0):
    return Observation(ts=0.0, embedding=np.zeros(8, np.float32), objects=list(objects),
                       ahead=ahead, left=left, right=right,
                       bias=0.0 if left == right else (right - left) / (left + right),
                       floor_conf=conf, nose_clear=nose)


def test_clear_view_drives_forward():
    cmd = Avoider().step(obs())
    assert cmd.left > 0 and cmd.right > 0 and cmd.left == pytest.approx(cmd.right)


def test_obstacle_ahead_turns_toward_the_open_side():
    cmd = Avoider().step(obs(ahead=0.1, left=0.9, right=0.1))
    assert cmd.left < 0 < cmd.right          # rotating left


def test_a_committed_turn_does_not_dither():
    av = Avoider()
    first = av.step(obs(ahead=0.1, left=0.9, right=0.1))
    second = av.step(obs(ahead=0.1, left=0.45, right=0.5))   # noise flips the bias
    assert np.sign(first.right) == np.sign(second.right)


def test_something_at_the_nose_backs_out():
    cmd = Avoider().step(obs(ahead=0.0, nose=False))
    assert cmd.left < 0 and cmd.right < 0


def test_speed_falls_off_as_clearance_shrinks():
    av = Avoider()
    fast = av.step(obs(ahead=1.0)).left
    slow = Avoider().step(obs(ahead=0.35)).left
    assert 0 < slow < fast


def test_avoider_overrides_a_steer_that_points_into_a_wall():
    """Language asks to go right; the reactive layer refuses because right is blocked."""
    cmd = Avoider().step(obs(ahead=0.05, left=0.9, right=0.05), steer=+1.0)
    assert cmd.left < 0 < cmd.right


@pytest.fixture
def pilot(tmp_path):
    memory = PlaceMemory(MemoryConfig(db_path=str(tmp_path / "m.db")))
    yield Pilot(memory, Avoider(RobotConfig(), PerceptionConfig()), speak=lambda s: None)
    memory.close()


def say(pilot, text, observation=None):
    return pilot.handle(RuleIntentParser().parse(text), observation)


def test_idle_pilot_holds_still(pilot):
    cmd = pilot.step(obs(), None)
    assert (cmd.left, cmd.right) == (0.0, 0.0)


def test_explore_then_stop(pilot):
    say(pilot, "explore")
    assert pilot.step(obs(), None).moving
    say(pilot, "stop")
    assert not pilot.step(obs(), None).moving


def test_find_steers_toward_the_target(pilot):
    say(pilot, "find the red cup")
    far_right = Detection("red object", 0.9, (0.75, 0.4, 0.85, 0.5))
    cmd = pilot.step(obs(objects=[far_right]), None)
    assert cmd.left > cmd.right              # turning right, toward the cup


def test_find_stops_on_arrival(pilot):
    say(pilot, "find the red cup")
    close = Detection("red object", 0.9, (0.3, 0.3, 0.7, 0.95))
    cmd = pilot.step(obs(objects=[close]), None)
    assert not cmd.moving and "arrived" in cmd.reason
    assert pilot.goal is None


def test_find_scans_when_the_target_is_not_visible(pilot):
    say(pilot, "find the red cup")
    cmd = pilot.step(obs(), None)
    assert cmd.moving and cmd.left == -cmd.right      # rotating in place


def test_goto_an_unknown_place_is_refused(pilot):
    assert "don't know" in say(pilot, "go to the kitchen")
    assert pilot.goal is None


def test_naming_and_navigating_to_a_place(pilot, desk):
    from pico.perception.scene import Perception
    from pico.perception.embedder import TileEmbedder

    perception = Perception(PerceptionConfig(detector="none"), embedder=TileEmbedder())
    stored = pilot.memory.add(perception.observe(desk(seed=7)))
    assert "office" in say(pilot, "this is the office", stored)
    assert "office" in say(pilot, "go to the office", stored)
    assert pilot.goal.kind == "goto" and pilot.goal.place_id == stored.place_id


def test_help_lists_the_vocabulary(pilot):
    assert "explore" in say(pilot, "help")


def test_mock_robot_clamps_and_records_motors():
    bot = MockRobot(RobotConfig())
    bot.set_motors(5.0, -5.0)
    assert bot.motors == (1.0, -1.0)
    bot.stop()
    assert bot.motors == (0.0, 0.0)
