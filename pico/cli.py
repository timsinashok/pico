"""Command line: run it, drive it, ask it things, measure it."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from pico.config import Config


def main(argv: list[str] | None = None) -> int:
    # Global flags are accepted on either side of the subcommand, because
    # `pico map --db x` is what everyone types first.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="JSON config file", default=argparse.SUPPRESS)
    common.add_argument("--db", help="override the memory database path",
                        default=argparse.SUPPRESS)
    common.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(
        prog="pico", description="A desk robot that remembers where it has been.")
    parser.add_argument("--config")
    parser.add_argument("--db")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="autonomous loop with voice control",
                           parents=[common])
    p_run.add_argument("--ticks", type=int, help="stop after N ticks")
    p_run.add_argument("--no-learn", action="store_true", help="do not write to memory")
    p_run.add_argument("--say", action="append", default=[],
                       help="inject a command at startup (repeatable); implies no mic")

    p_drive = sub.add_parser("drive", parents=[common],
                             help="teleoperate with the keyboard and record memory")
    p_drive.add_argument("--no-learn", action="store_true")

    sub.add_parser("map", parents=[common], help="print what the robot remembers")

    p_ask = sub.add_parser("ask", parents=[common],
                           help="ask the memory a question, no hardware needed")
    p_ask.add_argument("question", nargs="+")

    p_rec = sub.add_parser("record", parents=[common], help="save camera frames for offline work")
    p_rec.add_argument("folder")
    p_rec.add_argument("--n", type=int, default=200)
    p_rec.add_argument("--every", type=float, default=0.2, help="seconds between frames")

    p_rep = sub.add_parser("replay", parents=[common],
                           help="run perception and memory over recorded frames")
    p_rep.add_argument("folder")
    p_rep.add_argument("--fresh", action="store_true", help="wipe memory first")

    sub.add_parser("doctor", parents=[common], help="report which backends are available here")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = Config.load(args.config)
    if args.db:
        cfg.memory.db_path = args.db

    return {
        "run": _run, "drive": _drive, "map": _map, "ask": _ask,
        "record": _record, "replay": _replay, "doctor": _doctor,
    }[args.cmd](cfg, args)


# --------------------------------------------------------------------- run

def _run(cfg: Config, args) -> int:
    from pico.app.loop import Runtime
    from pico.voice.stt import Listener

    listener = None
    if args.say:
        class Scripted(Listener):
            def __init__(self, lines): self.lines = list(lines)
            def poll(self): return self.lines.pop(0) if self.lines else None
        listener = Scripted(args.say)

    rt = Runtime(cfg, learn=not args.no_learn, listener=listener)
    print("pico is running. say (or type) 'help' for the vocabulary, ctrl-c to quit.")
    rt.run(ticks=args.ticks, on_tick=lambda t: _status(t, rt))
    print()
    return 0


def _status(t, rt) -> None:
    if t.heard or t.said:
        print(t.line())
    elif t.n % 5 == 0:
        sys.stdout.write("\r" + t.line()[:110].ljust(110))
        sys.stdout.flush()


# ------------------------------------------------------------------- drive

DRIVE_KEYS = """
  w/s  forward / back      a/d  turn left / right     space  stop
  n    name this place     r    report                q      quit
"""


def _drive(cfg: Config, args) -> int:
    from pico.app.loop import Runtime

    rt = Runtime(cfg, learn=not args.no_learn, listener=None)
    rt.listener.stop()
    print("teleop. free-space and memory keep running while you drive." + DRIVE_KEYS)

    keys = _RawKeys()
    speed, turn = cfg.robot.max_speed, cfg.robot.turn_speed
    try:
        with keys:
            while True:
                frame = rt.camera.read()
                if frame is None:
                    break
                obs = rt.perception.observe(frame)
                match = rt.memory.locate(obs)
                if match:
                    obs.place_id, obs.place_name = match.place_id, match.name

                k = keys.get()
                if k == "q":
                    break
                if k == "n":
                    name = input("\nname for this place: ").strip()
                    if name and obs.place_id is not None:
                        rt.memory.name_place(obs.place_id, name)
                    continue
                if k == "r":
                    print("\n" + rt.pilot._report(obs))
                    continue
                cmd = {"w": (speed, speed), "s": (-speed, -speed),
                       "a": (-turn, turn), "d": (turn, -turn),
                       " ": (0.0, 0.0)}.get(k)
                if cmd:
                    rt.robot.set_motors(*cmd)

                if rt.learn and rt.robot.motors != (0.0, 0.0):
                    rt.memory.add(obs)
                sys.stdout.write(
                    f"\r{(match.display if match else 'new view'):<14s} "
                    f"ahead {obs.ahead:4.0%} | {', '.join(obs.labels)[:40]:<40s}")
                sys.stdout.flush()
                time.sleep(1.0 / cfg.tick_hz)
    finally:
        rt.close()
        print()
    return 0


class _RawKeys:
    """Non-blocking single-key reads on a POSIX terminal."""

    def __init__(self):
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self.old = None

    def __enter__(self):
        if self.fd is not None:
            import termios
            import tty
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self.old is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def get(self) -> str | None:
        if self.fd is None:
            return None
        import select
        r, _, _ = select.select([sys.stdin], [], [], 0)
        return sys.stdin.read(1).lower() if r else None


# --------------------------------------------------------------------- map

def _map(cfg: Config, args) -> int:
    from pico.memory.store import PlaceMemory

    with PlaceMemory(cfg.memory) as mem:
        stats = mem.stats()
        print(f"{_n(stats['places'], 'place')} | {_n(stats['observations'], 'observation')}"
              f" | {_n(stats['edges'], 'edge')} | {stats['embedding_dim']}-d views "
              f"({stats['bytes'] / 1024:.1f} KiB)\n")
        for p in mem.places():
            labels = ", ".join(f"{k} x{v}" for k, v in
                               sorted(p.labels.items(), key=lambda kv: -kv[1])[:6])
            print(f"  [{p.id:>3}] {p.display:<18s} {p.n_obs:>4} views   {labels}")
        edges = mem.db.execute("SELECT src, dst, n FROM edges ORDER BY src").fetchall()
        if edges:
            print("\n  transitions")
            for e in edges:
                print(f"    {e['src']:>3} -> {e['dst']:<3} x{e['n']}")
    return 0


def _n(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


# --------------------------------------------------------------------- ask

def _ask(cfg: Config, args) -> int:
    from pico.control.avoid import Avoider
    from pico.control.pilot import Pilot
    from pico.memory.store import PlaceMemory
    from pico.voice.intent import make_parser

    question = " ".join(args.question)
    with PlaceMemory(cfg.memory) as mem:
        pilot = Pilot(mem, Avoider(cfg.robot, cfg.perception))
        intent = make_parser(cfg.voice.llm_intent, cfg.voice.llm_model).parse(question)
        if intent.action in ("where", "report", "help"):
            print(pilot.handle(intent, None))
        else:
            print(f"{intent} - that one needs the robot running; try `pico run`.")
    return 0


# ------------------------------------------------------------------ record

def _record(cfg: Config, args) -> int:
    import numpy as np

    from pico.hardware.camera import make_camera

    out = Path(args.folder)
    out.mkdir(parents=True, exist_ok=True)
    cam = make_camera(cfg.camera)
    try:
        for i in range(args.n):
            frame = cam.read()
            if frame is None:
                break
            np.save(out / f"{i:05d}.npy", frame)
            sys.stdout.write(f"\rsaved {i + 1}/{args.n}")
            sys.stdout.flush()
            time.sleep(args.every)
    finally:
        cam.close()
        print(f"\nwrote frames to {out}")
    return 0


# ------------------------------------------------------------------ replay

def _replay(cfg: Config, args) -> int:
    from pico.hardware.camera import FolderCamera
    from pico.memory.store import PlaceMemory
    from pico.perception.scene import Perception

    cfg.camera.folder = args.folder
    cam = FolderCamera(cfg.camera)
    perception = Perception(cfg.perception)
    with PlaceMemory(cfg.memory) as mem:
        if args.fresh:
            mem.forget()
        new, seen = 0, 0
        for i, frame in enumerate(cam.frames()):
            obs = perception.observe(frame)
            before = len(mem.places())
            match = mem.locate(obs)
            mem.add(obs)
            new += len(mem.places()) > before
            seen += match is not None
            if i % 25 == 0:
                print(f"  frame {i:>5}  places={len(mem.places()):>3}  "
                      f"{'recognised ' + match.display if match else 'new view'}")
        print(f"\n{i + 1} frames -> {len(mem.places())} places "
              f"({new} created, {seen} frames recognised) | {json.dumps(mem.stats())}")
    return 0


# ------------------------------------------------------------------ doctor

def _doctor(cfg: Config, args) -> int:
    rows = []
    for label, fn in [
        ("jetbot motors", lambda: __import__("jetbot")),
        ("opencv (camera)", lambda: __import__("cv2").VideoCapture),
        ("torch (embeddings)", lambda: __import__("torch").__version__),
        ("ultralytics (detection)", lambda: __import__("ultralytics").__version__),
        ("faster-whisper (speech)", lambda: __import__("faster_whisper").__version__),
        ("sounddevice (mic)", lambda: __import__("sounddevice").query_devices),
        ("anthropic (llm intent)", lambda: __import__("anthropic").__version__),
    ]:
        try:
            fn()
            rows.append((label, "yes"))
        except Exception as exc:  # noqa: BLE001
            rows.append((label, f"no  ({exc.__class__.__name__})"))

    print("optional backends")
    for label, state in rows:
        print(f"  {label:<26s} {state}")

    from pico.hardware.camera import make_camera
    from pico.hardware.robot import make_robot
    from pico.perception.detector import make_detector
    from pico.perception.embedder import make_embedder

    cam = make_camera(cfg.camera)
    frame = cam.read()
    print("\nselected")
    print(f"  camera    {type(cam).__name__} -> "
          f"{'x'.join(map(str, frame.shape[:2][::-1])) if frame is not None else 'no frame'}")
    cam.close()
    robot = make_robot(cfg.robot)
    print(f"  robot     {type(robot).__name__}")
    robot.close()
    print(f"  detector  {type(make_detector(cfg.perception.detector)).__name__}")
    emb = make_embedder()
    print(f"  embedder  {type(emb).__name__} ({emb.dim}-d)")
    print(f"  memory    {cfg.memory.db_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
