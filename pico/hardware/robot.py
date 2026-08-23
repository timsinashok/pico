"""Motor abstraction: one interface, three bodies (JetBot, mock, replay)."""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod

from pico.config import RobotConfig

log = logging.getLogger("pico.robot")


class Robot(ABC):
    """Differential drive. Speeds are in [-1, 1]; positive is forward."""

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self._last = (0.0, 0.0)

    @abstractmethod
    def _write(self, left: float, right: float) -> None: ...

    def set_motors(self, left: float, right: float) -> None:
        left = _clamp(left) * self.cfg.left_trim
        right = _clamp(right) * self.cfg.right_trim
        self._last = (left, right)
        self._write(left, right)

    @property
    def motors(self) -> tuple[float, float]:
        return self._last

    def stop(self) -> None:
        self.set_motors(0.0, 0.0)

    def forward(self, speed: float | None = None) -> None:
        s = self.cfg.max_speed if speed is None else speed
        self.set_motors(s, s)

    def backward(self, speed: float | None = None) -> None:
        self.forward(-(self.cfg.max_speed if speed is None else speed))

    def turn_left(self, speed: float | None = None) -> None:
        s = self.cfg.turn_speed if speed is None else speed
        self.set_motors(-s, s)

    def turn_right(self, speed: float | None = None) -> None:
        s = self.cfg.turn_speed if speed is None else speed
        self.set_motors(s, -s)

    def nudge(self, left: float, right: float, seconds: float) -> None:
        """Blocking open-loop move. Use only outside the control loop."""
        self.set_motors(left, right)
        time.sleep(seconds)
        self.stop()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "Robot":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class JetBotRobot(Robot):
    """Wraps the stock ``jetbot.Robot`` (Adafruit motor HAT over I2C)."""

    def __init__(self, cfg: RobotConfig):
        super().__init__(cfg)
        from jetbot import Robot as _JetBot  # noqa: PLC0415  (Jetson-only import)

        self._bot = _JetBot()

    def _write(self, left: float, right: float) -> None:
        self._bot.left_motor.value = left
        self._bot.right_motor.value = right

    def close(self) -> None:
        self.stop()
        self._bot.stop()


class MockRobot(Robot):
    """Integrates a unicycle model so you can watch a pose without hardware."""

    WHEEL_BASE = 0.11      # m, JetBot chassis
    SPEED_AT_FULL = 0.30   # m/s at throttle 1.0 (rough; calibrate if you care)

    def __init__(self, cfg: RobotConfig, verbose: bool = False):
        super().__init__(cfg)
        self.x = self.y = self.theta = 0.0
        self.verbose = verbose
        self._t = time.monotonic()
        self._applied = (0.0, 0.0)

    def _write(self, left: float, right: float) -> None:
        """Integrate the *previous* command over elapsed time, then apply the new one."""
        now = time.monotonic()
        dt = min(now - self._t, 0.5)
        self._t = now
        vl, vr = (s * self.SPEED_AT_FULL for s in self._applied)
        self._applied = (left, right)
        v = (vl + vr) / 2.0
        w = (vr - vl) / self.WHEEL_BASE
        self.x += v * math.cos(self.theta) * dt
        self.y += v * math.sin(self.theta) * dt
        self.theta = (self.theta + w * dt + math.pi) % (2 * math.pi) - math.pi
        if self.verbose:
            log.info("motors L=%+.2f R=%+.2f  pose=(%.2f, %.2f, %.0f deg)",
                     left, right, self.x, self.y, math.degrees(self.theta))

    @property
    def pose(self) -> tuple[float, float, float]:
        self._write(*self._applied)  # integrate up to now without changing the command
        return (self.x, self.y, self.theta)


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def make_robot(cfg: RobotConfig) -> Robot:
    backend = cfg.backend
    if backend in ("auto", "jetbot"):
        try:
            return JetBotRobot(cfg)
        except Exception as exc:  # noqa: BLE001 - any import/I2C failure means no bot
            if backend == "jetbot":
                raise
            log.info("no JetBot hardware (%s); using MockRobot", exc.__class__.__name__)
    return MockRobot(cfg)
