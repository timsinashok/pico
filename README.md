# pico

A desk-sized robot that builds a memory of the places it has been, avoids
obstacles with no depth sensor, and takes spoken commands.

Built for a stock [NVIDIA JetBot](https://jetbot.org/master/) — camera, two
motors, a Jetson Nano, nothing else — but the whole system runs on a laptop with
a simulated chassis and a synthetic camera, so you can develop the interesting
parts without touching hardware.

```
                     🎤 speech
                        │
                 speech-to-text  (faster-whisper, or the keyboard)
                        │
                 "go to the red cup"
                        │
                   intent parser   (rules; Claude optional)
                        │
                  goal = find(red cup)
                        │
📷 camera ──► perception ──────────────────┐
              ├─ free space   (pure numpy) │
              ├─ detection    (yolo/colour)│
              └─ view embedding            │
                        │                  │
                        ▼                  │
                  PLACE MEMORY             │  every tick,
              ┌──────────────────┐         │  never blocked by
              │ views (sqlite)   │         │  speech or the network
              │ places + labels  │         │
              │ transitions      │         │
              └──────────────────┘         │
                        │                  │
                  "where am I?"            │
                        │                  │
                        ▼                  │
                     PILOT  ───────────────┘
              picks a steering *preference*
                        │
                        ▼
                    AVOIDER          ← has the final say
                        │
                     motors
                        │
                        🤖
```

The one rule that shapes everything: **language never reaches the motors.**
Speech sets a goal, the goal expresses a preference, and the reactive layer can
overrule that preference on any tick. A robot on a desk is one bad command away
from the floor.

## Try it in 30 seconds

No robot, no camera, no model downloads needed.

```bash
python -m pico doctor
```

```bash
python -m pico run --ticks 200 --say "explore" --db data/demo.db
```

```bash
python -m pico map --db data/demo.db
```

```bash
python -m pico ask --db data/demo.db "where is the red cup"
```

`doctor` tells you which optional backends are present and which fallbacks it
picked. Everything degrades to something that still works: no camera → a
synthetic desk, no JetBot → a simulated chassis with odometry, no torch → numpy
embeddings, no microphone → type your commands.

## On the JetBot

```bash
pip install -e ".[camera,detect,embed,voice]"
```

```bash
python -m pico --config config.jetbot.json run
```

Drive it yourself first and let it build a map, which is more fun than it
sounds:

```bash
python -m pico --config config.jetbot.json drive
```

`w/s` forward/back, `a/d` turn, `space` stop, `n` name this place, `r` report,
`q` quit.

## What you can say

| you say | it does |
|---|---|
| `explore` | wanders safely, recording places as it goes |
| `find the red cup` | scans, drives at it, stops when close |
| `go to the office` | routes through remembered places to a named one |
| `go home` | returns to the first place of the run |
| `this is the office` | names the place it is standing in |
| `where is the plant` | answers from memory |
| `what do you see` | describes the view, the place, and what changed |
| `stop` | stops |
| `forget everything` | wipes the map |

The rule parser handles all of it offline and instantly. Set
`voice.llm_intent: true` to route unmatched phrasings through Claude
(`claude-opus-5`, low effort, structured output) — it picks an action from the
same fixed vocabulary and falls back to the rules on any error. It never gets to
invent a motor command.

## How the three interesting parts work

### Free space without a depth sensor

The patch of desk immediately in front of the wheels is, by definition,
drivable. Learn its colour statistics, then ask every pixel "do you look like
that?". Whatever answers no is an obstacle — *or the edge of the desk*, which
the robot should avoid for exactly the same reason, and which this gets for free.

Two details make it work rather than half-work:

- Colour is compared in chromaticity space, so a shadow across the desk is not
  a wall.
- The floor model is **persistent and sceptical** (`FloorModel`). A single-frame
  reference patch has a nasty failure: park the robot's nose against a book and
  the book *becomes* the floor, inverting the whole estimate. The model only
  absorbs a new patch when it broadly agrees with what the robot has been
  driving on, so a sudden disagreement is reported as "something is under my
  nose" and triggers a back-out.

Runs at 64×48 in pure numpy — well under a millisecond, no GPU, no model file.

### Memory that is a map, not a folder of photos

A **place** is a cluster of views that look alike. An **edge** is "I drove from
this place to that one". There are no coordinates and nothing is optimised —
this is topological memory, not SLAM. It answers three questions:

- *Have I been here before?* — nearest neighbour over view embeddings
- *Where did I see the cup?* — per-place label counts
- *How do I get back?* — breadth-first search over edges

It also answers a fourth that geometric maps are bad at: *what changed?* Each
place records how often it saw each label, so moving the cup and coming back
gets you "something changed: red object is gone".

Navigation between places is visual homing — drive, re-measure similarity to the
target place, keep the move that improved it. Crude, honest about what a
camera-only robot can know, and precisely the thing SLAM would later replace.

### The experiment the architecture is for

How much memory does the robot actually *need* to know where it is?

```bash
python scripts/ablation.py --synthetic
```

```
representation              floats  bytes/view    top-1
--------------------------------------------------------
object labels only               3          12   12.5%
global colour histogram         24          96   33.3%
raw pixels 32x24              2304        9216  100.0%
spatial colour histogram       192         768   93.8%
tile embedding (numpy)         224         896  100.0%
mobilenet embedding            576        2304  100.0%
```

Every synthetic room contains the *same three objects* in different
arrangements, which is the whole point — real rooms are full of the same beige
furniture in different places. Object labels alone score at chance (12.5% = 1
in 8): knowing *what* is in a room tells you nothing about *which* room it is.
Spatial layout is what localises, and the 896-byte numpy descriptor matches both
the 9 KB of raw pixels and the 2.3 KB CNN.

Run it on your own desk by recording labelled clips into `data/rooms/<name>/`:

```bash
python -m pico record data/rooms/kitchen --n 120
```

```bash
python scripts/ablation.py --rooms data/rooms
```

## Layout

```
pico/
  config.py            all tunables, one JSON file overrides them
  hardware/            robot.py, camera.py  — real, mock, and replay bodies
  perception/          freespace.py, detector.py, embedder.py, scene.py
  memory/store.py      places, edges, labels, change detection (sqlite)
  control/             avoid.py (reflexes), pilot.py (goals)
  voice/               stt.py (mic or keyboard), intent.py (rules or Claude)
  app/loop.py          one tick: look, remember, listen, decide, drive
  cli.py               run | drive | map | ask | record | replay | doctor
scripts/ablation.py    memory representation vs localisation accuracy
tests/                 56 tests, no hardware required
```

```bash
python -m pytest -q
```

## Deliberately not built yet

- **SLAM.** The point is to find out how far camera-only topological memory
  gets first, so that adding SLAM later answers a question instead of just
  ticking a box.
- **Odometry.** The JetBot has no wheel encoders. `MockRobot` integrates a
  unicycle model so poses exist in simulation, but nothing depends on them.
- **Text-to-speech.** Replies print; `Runtime(speak=...)` takes any callable.
- **Semantic place naming.** Naming is manual (`this is the office`). Feeding
  the label set to a VLM to guess "this is a kitchen" is the natural next step
  and slots in above the memory layer, not into the control loop.
