"""The layer between "what you said" and "what the wheels do".

Holds one goal at a time and turns it into a steering *preference*. The
preference is advisory: every command still passes through the Avoider, which
can and does override it. Language never reaches the motors directly.

Navigation here is topological, not metric. With no odometry worth trusting and
no depth sensor, "go to the kitchen" cannot mean "drive to (1.4, 2.1)". It means
"move around and keep asking whether this view looks more like the kitchen than
the last one did" — visual homing by gradient ascent on view similarity. It is
crude, it is honest about what a camera-only robot can know, and it is the thing
SLAM would later replace.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from pico.control.avoid import Avoider, Command
from pico.memory.store import Match, PlaceMemory
from pico.perception.scene import Observation

log = logging.getLogger("pico.pilot")


@dataclass
class Goal:
    kind: str                       # explore | find | goto
    target: str = ""
    place_id: int | None = None
    route: list[int] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    ticks: int = 0

    def __str__(self) -> str:
        if self.kind == "goto" and self.route:
            return f"goto {self.target or self.place_id} via {self.route}"
        return f"{self.kind} {self.target}".strip()


class Pilot:
    ARRIVE_AREA = 0.10          # detection this big means "close enough"
    ARRIVE_BOTTOM = 0.92        # ...or its base is at the bottom of the frame
    SCAN_TICKS = 24             # ticks spent rotating before advancing
    ADVANCE_TICKS = 12
    GIVE_UP_S = 90.0

    def __init__(self, memory: PlaceMemory, avoider: Avoider, speak=print):
        self.memory = memory
        self.avoider = avoider
        self.speak = speak
        self.goal: Goal | None = None
        self.home: int | None = None
        self._sim_prev: float | None = None
        self._losing = 0
        self._scan_dir = 1.0

    # ------------------------------------------------------------- commanding

    def handle(self, intent, obs: Observation | None = None) -> str:
        """Act on a parsed intent. Returns the line to say back."""
        a, t = intent.action, intent.target

        if a in ("stop", "quit"):
            self.abort()
            return "stopping."
        if a == "explore":
            self.goal = Goal("explore")
            return "exploring. I'll remember what I see."
        if a == "find":
            self.goal = Goal("find", target=t)
            return f"looking for the {t}." if t else "find what?"
        if a == "goto":
            return self._start_goto(t, obs)
        if a == "home":
            if self.home is None:
                return "I don't have a starting point yet."
            return self._start_goto(str(self.home), obs, label="the start")
        if a == "remember":
            return self._name_here(t, obs)
        if a == "where":
            return self._where_is(t)
        if a == "report":
            return self._report(obs)
        if a == "forget":
            self.abort()
            self.memory.forget()
            self.home = None
            return "memory wiped."
        if a == "help":
            return ("try: explore | stop | find the red cup | go to the office | "
                    "this is the office | where is the plant | what do you see | "
                    "go home | forget everything")
        if a == "none":
            return ""
        return "I didn't understand that one."

    def abort(self) -> None:
        self.goal = None
        self._sim_prev, self._losing = None, 0
        self.avoider.reset()

    @property
    def status(self) -> str:
        return "idle" if self.goal is None else str(self.goal)

    # ----------------------------------------------------------------- moving

    def step(self, obs: Observation, match: Match | None) -> Command:
        if self.home is None and obs.place_id is not None:
            self.home = obs.place_id

        if self.goal is None:
            return Command(0.0, 0.0, "idle")

        self.goal.ticks += 1
        if time.time() - self.goal.started > self.GIVE_UP_S:
            goal = self.goal
            self.abort()
            self.speak(f"giving up on {goal}.")
            return Command(0.0, 0.0, "gave up")

        if self.goal.kind == "find":
            return self._step_find(obs)
        if self.goal.kind == "goto":
            return self._step_goto(obs, match)
        return self.avoider.step(obs)                    # explore

    def _step_find(self, obs: Observation) -> Command:
        det = obs.find(self.goal.target)
        if det is None:
            return self._search(obs)

        if det.area >= self.ARRIVE_AREA or det.box[3] >= self.ARRIVE_BOTTOM:
            target = self.goal.target
            self.abort()
            self.speak(f"found the {target}.")
            return Command(0.0, 0.0, f"arrived at {target}")

        # Steer at it; the avoider still decides whether that is drivable.
        return self.avoider.step(obs, steer=det.bearing)

    def _step_goto(self, obs: Observation, match: Match | None) -> Command:
        hop = self.goal.route[0] if self.goal.route else self.goal.place_id
        if hop is None:
            self.abort()
            return Command(0.0, 0.0, "no destination")

        if match and match.place_id == hop:
            self.goal.route = self.goal.route[1:]
            self._sim_prev, self._losing = None, 0
            if not self.goal.route:
                place = self.memory.place(hop)
                self.abort()
                self.speak(f"arrived at {place.display if place else hop}.")
                return Command(0.0, 0.0, "arrived")
            self.speak(f"reached {hop}, heading for {self.goal.route[0]}.")

        return self._home_toward(self.goal.route[0] if self.goal.route else hop, obs)

    def _home_toward(self, place_id: int, obs: Observation) -> Command:
        """Gradient ascent on view similarity: keep the move that improved it."""
        centroid = self.memory.centroid(place_id)
        if centroid is None or centroid.shape != obs.embedding.shape:
            return self.avoider.step(obs)

        sim = float(centroid @ obs.embedding)
        improving = self._sim_prev is None or sim >= self._sim_prev - 1e-4
        self._sim_prev = sim

        if improving:
            self._losing = 0
            return self.avoider.step(obs)                 # carry on, avoider steers
        self._losing += 1
        if self._losing >= 3:                             # wrong way for a while
            self._losing = 0
            self._scan_dir *= -1.0
        return self._rotate(obs, self._scan_dir, "casting about for a better view")

    def _search(self, obs: Observation) -> Command:
        """Rotate to sweep the scene, then advance, then sweep again."""
        phase = self.goal.ticks % (self.SCAN_TICKS + self.ADVANCE_TICKS)
        if phase < self.SCAN_TICKS:
            return self._rotate(obs, self._scan_dir, f"scanning for {self.goal.target}")
        return self.avoider.step(obs)

    def _rotate(self, obs: Observation, direction: float, why: str) -> Command:
        if not obs.nose_clear or obs.floor_conf < 0.5:
            return self.avoider.step(obs)                 # back out first
        t = self.avoider.rc.turn_speed
        return Command(t * direction, -t * direction, why)

    # ---------------------------------------------------------------- answers

    def _start_goto(self, ref: str, obs: Observation | None, label: str = "") -> str:
        place = self.memory.resolve(ref)
        if place is None:
            return f"I don't know a place called {ref!r}."
        here = obs.place_id if obs and obs.place_id is not None else self.memory.last_place
        route = self.memory.route(here, place.id) if here is not None else [place.id]
        self.goal = Goal("goto", target=label or place.display, place_id=place.id,
                         route=route[1:] or [place.id])
        self._sim_prev, self._losing = None, 0
        via = f" via {' -> '.join(str(p) for p in route)}" if len(route) > 2 else ""
        return f"heading to {label or place.display}{via}."

    def _name_here(self, name: str, obs: Observation | None) -> str:
        if not name:
            return "call this place what?"
        pid = obs.place_id if obs else self.memory.last_place
        if pid is None:
            return "I haven't stored a view of this place yet."
        self.memory.name_place(pid, name)
        return f"noted - place {pid} is {name}."

    def _where_is(self, label: str) -> str:
        if not label:
            return "where is what?"
        hits = self.memory.where_is(label)
        if not hits:
            return f"I haven't seen a {label}."
        place, n = hits[0]
        extra = f" (and {len(hits) - 1} other place{'s' if len(hits) > 2 else ''})" if len(hits) > 1 else ""
        return f"I saw {label} at {place.display}, {n} time{'s' if n > 1 else ''}{extra}."

    def _report(self, obs: Observation | None) -> str:
        stats = self.memory.stats()
        if obs is None:                       # asked offline, so answer from memory alone
            if not stats["observations"]:
                return "my memory is empty."
            named = [p.display for p in self.memory.places()]
            return (f"I remember {_plural(stats['places'], 'place')} from "
                    f"{_plural(stats['observations'], 'view')}: {', '.join(named)}.")
        bits = [f"I see {', '.join(obs.labels) if obs.labels else 'nothing I recognise'}",
                f"clearance ahead {obs.ahead:.0%}"]
        if obs.place_id is not None:
            place = self.memory.place(obs.place_id)
            bits.append(f"this is {place.display}" if place else "")
            changed = self.memory.changes(obs.place_id, obs.labels)
            if changed["missing"]:
                bits.append(f"something changed: {', '.join(changed['missing'])} is gone")
            if changed["new"]:
                bits.append(f"new here: {', '.join(changed['new'])}")
        bits.append(f"{_plural(stats['places'], 'place')}, "
                    f"{_plural(stats['observations'], 'view')} remembered")
        return ". ".join(b for b in bits if b) + "."


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"
