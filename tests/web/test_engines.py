"""The real photo engine without its model files: which photos may answer (needs only FAISS)."""
import numpy as np
import pytest

from car_part_retrieval.vector_search import VectorIndex
from backend.engines import ClipPhotoEngine, Engines

req = pytest.mark.req


def direction(score, axis):
    """A unit vector with this similarity to the query (1, 0, 0, 0)."""
    v = np.zeros(4, dtype="float32")
    v[0], v[axis] = score, np.sqrt(1 - score ** 2)
    return v


@pytest.fixture
def engine():
    e = ClipPhotoEngine.__new__(ClipPhotoEngine)               # no model is loaded
    e._apply, e._adapter, e.threshold, e.low_threshold = lambda _, x: x, None, 0.8, 0.65
    study = np.stack([direction(0.70, 1), direction(0.50, 2), direction(0.40, 3)])
    e._base, e._shop = VectorIndex(study, ["STARTER", "BATTERY", "BATTERY"]), None
    return e


QUERY = np.array([1, 0, 0, 0], dtype="float32")


@req("FR-16")
def test_a_shop_photo_answers_only_from_the_strict_limit_on(engine):
    assert [code for code, _ in engine.nearest(QUERY)] == ["STARTER", "BATTERY", "BATTERY"]
    engine.set_shop_photos(np.stack([direction(0.79, 2), direction(0.78, 3)]), ["RIM", "RIM"])
    assert "RIM" not in [code for code, _ in engine.nearest(QUERY)]      # more similar, but not sure enough
    engine.set_shop_photos(np.stack([direction(0.79, 2), direction(0.81, 3)]), ["RIM", "RADIATOR"])
    near = engine.nearest(QUERY, k=2)
    assert [code for code, _ in near] == ["RADIATOR", "STARTER"] and near[0][1] == pytest.approx(0.81)


@req("FR-16")
def test_without_shop_photos_only_the_study_photos_are_searched(engine):
    engine.set_shop_photos(np.zeros((0, 4)), [])
    assert engine._shop is None and len(engine.nearest(QUERY, k=60)) == 3


@req("NFR-01")
def test_a_model_is_loaded_once_and_only_when_it_is_needed():
    made = []
    engines = Engines({"photo": lambda: made.append("photo") or "P", "label": lambda: made.append("label") or "L",
                       "text": lambda: made.append("text") or "T"})
    assert engines.ready() == {"photo": False, "label": False, "text": False}
    assert (engines.photo, engines.photo, made) == ("P", "P", ["photo"])
    engines.warm_up()
    assert made == ["photo", "label", "text"] and all(engines.ready().values())
