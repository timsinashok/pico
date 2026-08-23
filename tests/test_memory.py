import numpy as np
import pytest

from pico.config import MemoryConfig, PerceptionConfig
from pico.memory.store import PlaceMemory
from pico.perception.detector import ColorBlobDetector
from pico.perception.embedder import TileEmbedder
from pico.perception.scene import Perception


@pytest.fixture
def kit(tmp_path):
    perception = Perception(PerceptionConfig(), detector=ColorBlobDetector(),
                            embedder=TileEmbedder())
    memory = PlaceMemory(MemoryConfig(db_path=str(tmp_path / "m.db")))
    yield perception, memory
    memory.close()


def tour(perception, memory, desk, rooms=(1, 2, 3, 4), shifts=(-8, -4, 0, 4, 8)):
    ids = {}
    for room in rooms:
        for s in shifts:
            obs = memory.add(perception.observe(np.roll(desk(seed=room), s, axis=1)))
        ids[room] = obs.place_id
    return ids


def test_a_tour_creates_one_place_per_room(kit, desk):
    perception, memory = kit
    ids = tour(perception, memory, desk)
    assert len(set(ids.values())) == 4
    assert memory.stats()["observations"] == 20


def test_revisiting_recognises_the_right_place(kit, desk):
    perception, memory = kit
    ids = tour(perception, memory, desk)
    for room, place_id in ids.items():
        match = memory.locate(perception.observe(np.roll(desk(seed=room), 2, axis=1)))
        assert match is not None and match.place_id == place_id


def test_an_unseen_room_is_not_recognised(kit, desk):
    perception, memory = kit
    tour(perception, memory, desk)
    assert memory.locate(perception.observe(desk(seed=99))) is None


def test_edges_record_the_order_places_were_visited(kit, desk):
    perception, memory = kit
    ids = tour(perception, memory, desk)
    assert memory.route(ids[1], ids[4]) == [ids[1], ids[2], ids[3], ids[4]]
    assert memory.route(ids[4], ids[1]) == [ids[4], ids[3], ids[2], ids[1]]


def test_naming_and_lookup_by_name(kit, desk):
    perception, memory = kit
    ids = tour(perception, memory, desk)
    memory.name_place(ids[2], "the office")
    assert memory.resolve("office").id == ids[2]
    assert memory.place(ids[2]).display == "the office"


def test_where_is_points_at_the_place_with_most_sightings(kit, desk):
    perception, memory = kit
    tour(perception, memory, desk)
    label = next(iter(memory.places()[0].labels))
    hits = memory.where_is(label.split()[0])
    assert hits and hits[0][1] >= 1


def test_change_detection_flags_a_missing_object(kit, desk):
    perception, memory = kit
    ids = tour(perception, memory, desk, rooms=(1,))
    place = memory.place(ids[1])
    expected = sorted(place.expected())
    assert expected, "a place visited five times should expect something"
    changed = memory.changes(ids[1], [])
    assert changed["missing"] == expected
    assert memory.changes(ids[1], expected)["missing"] == []


def test_forget_empties_the_database(kit, desk):
    perception, memory = kit
    tour(perception, memory, desk)
    memory.forget()
    assert memory.stats()["observations"] == 0 and memory.places() == []
