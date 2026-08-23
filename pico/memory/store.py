"""Place memory: a topological map the robot writes by itself.

Not SLAM. There are no metric coordinates and nothing is optimised. A *place*
is a cluster of views that look alike; an *edge* is "I drove from this place to
that one". That is enough to answer the three questions the demo cares about:

    have I been here before?      -> nearest-neighbour over view embeddings
    where did I see the cup?      -> label counts per place
    how do I get back to start?   -> breadth-first search over edges

Storage is one sqlite file, so a run survives a reboot and can be inspected
with any sqlite client.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pico.config import MemoryConfig
from pico.perception.scene import Observation

SCHEMA = """
CREATE TABLE IF NOT EXISTS places (
    id INTEGER PRIMARY KEY,
    name TEXT,
    created REAL NOT NULL,
    n_obs INTEGER NOT NULL DEFAULT 0,
    centroid BLOB NOT NULL,
    labels TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    place_id INTEGER NOT NULL REFERENCES places(id),
    embedding BLOB NOT NULL,
    objects TEXT NOT NULL DEFAULT '[]',
    free TEXT NOT NULL DEFAULT '{}',
    pose TEXT
);
CREATE TABLE IF NOT EXISTS edges (
    src INTEGER NOT NULL, dst INTEGER NOT NULL, n INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (src, dst)
);
CREATE INDEX IF NOT EXISTS obs_place ON observations(place_id);
"""


@dataclass
class Match:
    place_id: int
    similarity: float
    obs_id: int
    name: str | None = None

    @property
    def display(self) -> str:
        return self.name or f"place {self.place_id}"


@dataclass
class Place:
    id: int
    name: str | None
    created: float
    n_obs: int
    labels: dict[str, int]

    @property
    def display(self) -> str:
        return self.name or f"place {self.id}"

    def expected(self, ratio: float = 0.4) -> set[str]:
        """Labels seen in enough of this place's visits to count as furniture."""
        return {k for k, v in self.labels.items() if v >= max(2, ratio * self.n_obs)}


class PlaceMemory:
    def __init__(self, cfg: MemoryConfig | None = None, path: str | None = None):
        self.cfg = cfg or MemoryConfig()
        db = Path(path or self.cfg.db_path)
        db.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()
        self.last_place: int | None = None
        self._cache: tuple[np.ndarray, list[tuple[int, int]]] | None = None

    # ---------------------------------------------------------------- queries

    def _matrix(self) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """(N, D) embedding matrix plus parallel [(obs_id, place_id)] index."""
        if self._cache is None:
            rows = self.db.execute(
                "SELECT id, place_id, embedding FROM observations ORDER BY id").fetchall()
            if rows:
                mat = np.stack([np.frombuffer(r["embedding"], np.float32) for r in rows])
            else:
                mat = np.zeros((0, 0), np.float32)
            self._cache = (mat, [(r["id"], r["place_id"]) for r in rows])
        return self._cache

    def recognise(self, embedding: np.ndarray, k: int = 5) -> list[Match]:
        """Top-k most similar stored views, best first."""
        mat, index = self._matrix()
        if not len(index) or mat.shape[1] != embedding.shape[0]:
            return []
        sims = mat @ embedding.astype(np.float32)
        order = np.argsort(sims)[::-1][:k]
        names = {p.id: p.name for p in self.places()}
        return [Match(place_id=index[i][1], similarity=float(sims[i]),
                      obs_id=index[i][0], name=names.get(index[i][1])) for i in order]

    def locate(self, obs: Observation) -> Match | None:
        """Best guess at where we are now, or None if this view is unfamiliar."""
        top = self.recognise(obs.embedding, k=1)
        if top and top[0].similarity >= self.cfg.recognised:
            return top[0]
        return None

    def places(self) -> list[Place]:
        return [Place(id=r["id"], name=r["name"], created=r["created"],
                      n_obs=r["n_obs"], labels=json.loads(r["labels"]))
                for r in self.db.execute("SELECT * FROM places ORDER BY id")]

    def place(self, place_id: int) -> Place | None:
        r = self.db.execute("SELECT * FROM places WHERE id=?", (place_id,)).fetchone()
        return None if r is None else Place(id=r["id"], name=r["name"], created=r["created"],
                                            n_obs=r["n_obs"], labels=json.loads(r["labels"]))

    def resolve(self, ref: str | int) -> Place | None:
        """Look a place up by id, exact name, or substring of a name."""
        if isinstance(ref, int) or str(ref).isdigit():
            return self.place(int(ref))
        text = str(ref).lower().strip()
        found = [p for p in self.places() if p.name and p.name.lower() == text]
        found = found or [p for p in self.places() if p.name and text in p.name.lower()]
        return found[0] if found else None

    def centroid(self, place_id: int) -> np.ndarray | None:
        r = self.db.execute("SELECT centroid FROM places WHERE id=?", (place_id,)).fetchone()
        return None if r is None else np.frombuffer(r["centroid"], np.float32)

    def where_is(self, label: str) -> list[tuple[Place, int]]:
        """Places that have seen a label, most sightings first."""
        want = label.lower().strip()
        hits = []
        for p in self.places():
            n = sum(v for k, v in p.labels.items()
                    if want in k.lower() or any(w in k.lower() for w in want.split()))
            if n:
                hits.append((p, n))
        return sorted(hits, key=lambda t: t[1], reverse=True)

    def changes(self, place_id: int, current: list[str]) -> dict[str, list[str]]:
        """What is different about this place compared with previous visits."""
        p = self.place(place_id)
        if p is None:
            return {"missing": [], "new": []}
        now, expected = set(current), p.expected()
        return {"missing": sorted(expected - now),
                "new": sorted(now - set(p.labels))}

    def route(self, src: int, dst: int) -> list[int]:
        """Shortest known sequence of places from src to dst ([] if unreachable)."""
        if src == dst:
            return [src]
        adj: dict[int, set[int]] = {}
        for r in self.db.execute("SELECT src, dst FROM edges"):
            adj.setdefault(r["src"], set()).add(r["dst"])
            adj.setdefault(r["dst"], set()).add(r["src"])  # the robot can turn around
        q, seen = deque([[src]]), {src}
        while q:
            path = q.popleft()
            for nxt in adj.get(path[-1], ()):
                if nxt in seen:
                    continue
                if nxt == dst:
                    return path + [nxt]
                seen.add(nxt)
                q.append(path + [nxt])
        return []

    def stats(self) -> dict:
        n_obs = self.db.execute("SELECT COUNT(*) c FROM observations").fetchone()["c"]
        n_pl = self.db.execute("SELECT COUNT(*) c FROM places").fetchone()["c"]
        n_ed = self.db.execute("SELECT COUNT(*) c FROM edges").fetchone()["c"]
        mat, _ = self._matrix()
        return {"observations": n_obs, "places": n_pl, "edges": n_ed,
                "embedding_dim": int(mat.shape[1]) if mat.size else 0,
                "bytes": mat.nbytes}

    # ----------------------------------------------------------------- writes

    def add(self, obs: Observation) -> Observation:
        """Store an observation, attaching it to a known place or creating one."""
        top = self.recognise(obs.embedding, k=1)
        if top and top[0].similarity >= self.cfg.same_place:
            place_id = top[0].place_id
        else:
            place_id = self._new_place(obs)

        emb = obs.embedding.astype(np.float32)
        cur = self.db.execute(
            "INSERT INTO observations (ts, place_id, embedding, objects, free, pose) "
            "VALUES (?,?,?,?,?,?)",
            (obs.ts, place_id, emb.tobytes(), json.dumps([o.to_dict() for o in obs.objects]),
             json.dumps(obs.to_dict()["free"]),
             None if obs.pose is None else json.dumps(list(obs.pose))))
        self._touch_place(place_id, obs)
        if self.last_place is not None and self.last_place != place_id:
            self.db.execute(
                "INSERT INTO edges (src, dst) VALUES (?,?) "
                "ON CONFLICT(src, dst) DO UPDATE SET n = n + 1", (self.last_place, place_id))
        self.last_place = place_id
        self.db.commit()

        self._invalidate(emb, cur.lastrowid, place_id)
        p = self.place(place_id)
        obs.place_id = place_id
        obs.place_name = p.name if p else None
        return obs

    def name_place(self, place_id: int, name: str) -> None:
        self.db.execute("UPDATE places SET name=? WHERE id=?", (name, place_id))
        self.db.commit()

    def forget(self) -> None:
        self.db.executescript("DELETE FROM observations; DELETE FROM places; DELETE FROM edges;")
        self.db.commit()
        self.last_place, self._cache = None, None

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "PlaceMemory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------- private

    def _new_place(self, obs: Observation) -> int:
        cur = self.db.execute(
            "INSERT INTO places (name, created, n_obs, centroid, labels) VALUES (?,?,?,?,?)",
            (None, time.time(), 0, obs.embedding.astype(np.float32).tobytes(), "{}"))
        return int(cur.lastrowid)

    def _touch_place(self, place_id: int, obs: Observation) -> None:
        row = self.db.execute("SELECT n_obs, centroid, labels FROM places WHERE id=?",
                              (place_id,)).fetchone()
        n = row["n_obs"]
        centroid = np.frombuffer(row["centroid"], np.float32)
        emb = obs.embedding.astype(np.float32)
        merged = (centroid * n + emb) / (n + 1) if centroid.shape == emb.shape else emb
        merged = merged / (np.linalg.norm(merged) + 1e-6)
        labels = json.loads(row["labels"])
        for label in obs.labels:
            labels[label] = labels.get(label, 0) + 1
        self.db.execute("UPDATE places SET n_obs=?, centroid=?, labels=? WHERE id=?",
                        (n + 1, merged.astype(np.float32).tobytes(), json.dumps(labels), place_id))

    def _invalidate(self, emb: np.ndarray, obs_id: int, place_id: int) -> None:
        """Append to the cached matrix instead of re-reading the whole table."""
        if self._cache is None:
            return
        mat, index = self._cache
        mat = emb[None] if mat.size == 0 else np.vstack([mat, emb[None]])
        self._cache = (mat, index + [(obs_id, place_id)])
