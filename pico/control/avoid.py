"""Reactive layer: the part that keeps the robot on the desk.

Runs every tick and has the final say on the motors. Everything above it
(missions, memory, language) only ever expresses a *preference* for which way
to go; if the surface ahead is not drivable, this layer overrides it.
"""

from __future__ import annotations

from dataclasses import dataclass

from pico.config import PerceptionConfig, RobotConfig
from pico.perception.scene import Observation


@dataclass
class Command:
    left: float
    right: float
    reason: str

    @property
    def moving(self) -> bool:
        return abs(self.left) > 1e-3 or abs(self.right) > 1e-3


class Avoider:
    """Steer toward open space; back out of dead ends; refuse to drive blind.

    Keeps a little state so the robot commits to a turn direction instead of
    dithering left-right in front of an obstacle.
    """

    def __init__(self, robot_cfg: RobotConfig | None = None,
                 perc_cfg: PerceptionConfig | None = None,
                 steer_gain: float = 0.9, escape_ticks: int = 6):
        self.rc = robot_cfg or RobotConfig()
        self.pc = perc_cfg or PerceptionConfig()
        self.steer_gain = steer_gain
        self.escape_ticks = escape_ticks
        self._turn = 0.0        # committed turn direction, -1 left / +1 right
        self._escape = 0        # ticks left of the reverse manoeuvre

    def reset(self) -> None:
        self._turn, self._escape = 0.0, 0

    def step(self, obs: Observation, steer: float = 0.0) -> Command:
        """``steer`` is the preference from above: -1 hard left .. +1 hard right."""
        v, t = self.rc.max_speed, self.rc.turn_speed

        if self._escape > 0:                       # finish what we started
            self._escape -= 1
            if self._escape > self.escape_ticks // 2:
                return Command(-v * 0.6, -v * 0.6, "backing out")
            d = self._turn or 1.0
            return Command(t * d, -t * d, "turning around")

        nose_blocked = (not obs.nose_clear) or obs.floor_conf < 0.5
        blocked = nose_blocked or obs.ahead < self.pc.min_free
        both_sides_blocked = max(obs.left, obs.right) < self.pc.min_free

        if blocked and (both_sides_blocked or nose_blocked):
            self._escape = self.escape_ticks
            self._turn = -1.0 if obs.left >= obs.right else 1.0
            return Command(-v * 0.6, -v * 0.6,
                           "something under the nose - backing out" if nose_blocked
                           else "boxed in - backing out")

        if blocked:
            if self._turn == 0.0:
                self._turn = 1.0 if obs.right >= obs.left else -1.0
            d = self._turn
            return Command(t * d, -t * d,
                           f"obstacle ahead - turning {'right' if d > 0 else 'left'}")

        self._turn = 0.0
        # Blend the caller's preference with the pull toward open space, then
        # slow down as the gap ahead closes.
        drift = _clamp(0.6 * steer + 0.4 * obs.bias)
        speed = v * _clamp((obs.ahead - self.pc.min_free) / 0.35, 0.35, 1.0)
        turn = self.steer_gain * drift * speed
        return Command(_clamp(speed + turn), _clamp(speed - turn),
                       "clear" if abs(drift) < 0.15 else "steering to open space")


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v
