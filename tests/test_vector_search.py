"""FAISS gives the same answers as comparing every pair by hand (car_part_retrieval/vector_search.py)."""
import numpy as np
import pytest

from car_part_retrieval.vector_search import VectorIndex


def unit(n, dim=32, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


VECTORS, QUERY = unit(500), unit(1, seed=9)[0]
ALL = VECTORS @ QUERY


@pytest.mark.req("FR-01", "FR-06")
def test_nearest_is_the_same_as_sorting_all_pairs():
    index = VectorIndex(VECTORS, [f"part {i}" for i in range(500)])
    best = np.argsort(-ALL)[:7]
    found = index.nearest(QUERY, 7)
    assert [name for name, _ in found] == [f"part {i}" for i in best]
    assert [s for _, s in found] == pytest.approx(ALL[best].tolist(), abs=1e-5)


@pytest.mark.req("FR-01")
def test_similarity_of_chosen_rows_keeps_their_order():
    rows = np.random.default_rng(1).permutation(500)[:60]
    index = VectorIndex(VECTORS, range(500))
    assert index.similarity(QUERY, rows) == pytest.approx(ALL[rows], abs=1e-5)
    assert len(index.similarity(QUERY, [])) == 0


def test_more_answers_than_vectors_and_wrong_number_of_names():
    assert len(VectorIndex(VECTORS[:3], ["a", "b", "c"]).nearest(QUERY, 10)) == 3
    with pytest.raises(ValueError, match="3 vectors but 2 names"):
        VectorIndex(VECTORS[:3], ["a", "b"])
