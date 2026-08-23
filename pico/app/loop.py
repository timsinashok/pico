"""The runtime: one tick = look, remember, listen, decide, drive.

Ordering matters. Perception and the reactive layer run every tick and never
wait on anything; speech is polled, never awaited; memory writes are rate
limited. The slow, clever parts of the system are kept off the path that keeps
the robot on the desk.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from pico.config import Config
from pico.control.avoid import Avoider, Command
from pico.control.pilot import Pilot
from pico.hardware.camera import Camera, make_camera
from pico.hardware.robot import MockRobot, Robot, make_robot
from pico.memory.store import PlaceMemory
from pico.perception.scene import Observation, Perception
from pico.voice.intent import make_parser
from pico.voice.stt import Listener, make_listener

log = logging.getLogger("pico.loop")


@dataclass
class Tick:
    n: int
    obs: Observation
    command: Command
    heard: str = ""
    said: str = ""
    recognised: str = ""

    def line(self) -> str:
        where = self.recognised or "new view"
        return (f"[{self.n:05d}] {where:<14s} ahead {self.obs.ahead:4.0%} "
                f"L{self.obs.left:4.0%} R{self.obs.right:4.0%} "
                f"| {self.command.left:+.2f},{self.command.right:+.2f} "
                f"| {self.command.reason}")


class Runtime:
    def __init__(self, cfg: Config | None = None, *, learn: bool = True,
                 camera: Camera | None = None, robot: Robot | None = None,
                 memory: PlaceMemory | None = None, listener: Listener | None = None,
                 speak=None):
        self.cfg = cfg or Config()
        self.camera = camera or make_camera(self.cfg.camera)
        self.robot = robot or make_robot(self.cfg.robot)
        self.memory = memory or PlaceMemory(self.cfg.memory)
        self.perception = Perception(self.cfg.perception)
        self.avoider = Avoider(self.cfg.robot, self.cfg.perception)
        self.speak = speak or (lambda text: print(f"pico: {text}"))
        self.pilot = Pilot(self.memory, self.avoider, speak=self.speak)
        self.parser = make_parser(self.cfg.voice.llm_intent, self.cfg.voice.llm_model)
        self.listener = listener if listener is not None else make_listener(
            self.cfg.voice.backend, self.cfg.voice.model, self.cfg.voice.device,
            self.cfg.voice.energy)
        self.learn = learn
        self.n = 0
        self.running = False
        self._last_write = 0.0

    # ------------------------------------------------------------------ ticks

    def tick(self) -> Tick | None:
        frame = self.camera.read()
        if frame is None:
            return None

        pose = self.robot.pose if isinstance(self.robot, MockRobot) else None
        obs = self.perception.observe(frame, pose)

        match = self.memory.locate(obs)
        if match:
            obs.place_id, obs.place_name = match.place_id, match.name

        heard = self.listener.poll() or ""
        said = ""
        if heard:
            intent = self.parser.parse(heard)
            log.info("heard %r -> %s", heard, intent)
            said = self.pilot.handle(intent, obs)
            if said:
                self.speak(said)
            if intent.action == "quit":
                self.running = False

        command = self.pilot.step(obs, match)
        self.robot.set_motors(command.left, command.right)

        if self.learn and self._should_write(command):
            self.memory.add(obs)
            self._last_write = time.time()

        self.n += 1
        return Tick(self.n, obs, command, heard, said,
                    recognised=match.display if match else "")

    def _should_write(self, command: Command) -> bool:
        if time.time() - self._last_write < self.cfg.memory.min_gap_s:
            return False
        return command.moving or self.n == 0

    # ------------------------------------------------------------------- loop

    def run(self, ticks: int | None = None, on_tick=None) -> None:
        self.running = True
        self.listener.start()
        period = 1.0 / self.cfg.tick_hz
        try:
            while self.running and (ticks is None or self.n < ticks):
                start = time.monotonic()
                t = self.tick()
                if t is None:
                    break
                if on_tick:
                    on_tick(t)
                time.sleep(max(0.0, period - (time.monotonic() - start)))
        except KeyboardInterrupt:
            self.speak("interrupted.")
        finally:
            self.close()

    def close(self) -> None:
        self.running = False
        self.robot.close()
        self.camera.close()
        self.listener.stop()
        self.memory.close()
