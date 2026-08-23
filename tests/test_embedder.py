from pico.perception.embedder import TileEmbedder


def test_embedding_is_unit_length(desk):
    v = TileEmbedder().embed(desk(seed=1))
    assert abs(float((v * v).sum()) - 1.0) < 1e-4


def test_same_view_matches_itself(desk):
    e = TileEmbedder()
    assert e.similarity(e.embed(desk(seed=1)), e.embed(desk(seed=1))) > 0.999


def test_different_scenes_separate_from_small_viewpoint_change(desk):
    """The property place recognition depends on: within-place > between-place."""
    import numpy as np

    e = TileEmbedder()
    base = desk(seed=1)
    same = e.similarity(e.embed(base), e.embed(np.roll(base, 16, axis=1)))
    other = max(e.similarity(e.embed(base), e.embed(desk(seed=s))) for s in (2, 3, 4))
    assert same > other + 0.1
