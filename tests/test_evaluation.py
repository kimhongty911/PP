"""Unit tests for the evaluation helpers (car_part_retrieval/evaluation.py), the adapter
(car_part_retrieval/clip_adapter.py) and the senior score formula (car_part_retrieval/senior_rules.py).
No dataset needed: small made-up numbers.

Run either way:
    pytest                    # from the project root (car-part-retrieval)
    python tests/test_evaluation.py # no pytest needed; prints PASS/FAIL
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np
from PIL import Image

from car_part_retrieval.clip_adapter import ResidualAdapter, apply_adapter, train_adapter
from car_part_retrieval.evaluation import auroc, choose_t, class_groups, nomatch_metrics, recall, search
from car_part_retrieval.senior_rules import NO_MATCH_THRESHOLD, rejected_by_validator, senior_score


def unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("float32")


# ---- search + recall ---------------------------------------------------------------
def test_search_and_class_level_recall():
    g = unit(np.eye(4, dtype="float32"))
    g_lab = np.array(["A", "B", "C", "D"])
    q = unit(np.array([[1, 0.1, 0, 0], [0, 0, 0.2, 1]], dtype="float32"))
    scores, ids = search(g, q, 2)
    assert ids[:, 0].tolist() == [0, 3]
    assert scores[0, 0] > scores[0, 1]
    r = recall(g_lab, np.array(["A", "C"]), ids)
    assert r == {"R@1": 0.5, "R@5": 1.0}     # 'C' is 2nd for query 2; k > n is fine


# ---- No Match threshold ----------------------------------------------------------
def test_choose_t_is_the_lowest_t_with_far_at_most_10_percent():
    hidden = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.97])
    t = choose_t(known=np.array([0.9, 0.95]), hidden=hidden)
    assert abs(t - 0.855) < 1e-9          # only 0.97 (1 of 10) is still accepted
    assert (hidden >= t).mean() <= 0.10


def test_nomatch_metrics_counts():
    m = nomatch_metrics(known_score=[0.9, 0.8, 0.5], known_correct=np.array([True, False, True]),
                        hidden_score=[0.95, 0.3, 0.2, 0.1], t=0.7)
    assert m["FAR"] == 0.25 and m["CRR"] == 0.75
    assert abs(m["FRR"] - 1 / 3) < 1e-9
    assert abs(m["known_correct_answer"] - 1 / 3) < 1e-9
    assert abs(m["known_wrong_answer"] - 1 / 3) < 1e-9


def test_auroc_edges():
    assert auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auroc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_class_groups_hide_every_class_exactly_once():
    classes = [f"C{i:02d}" for i in range(40)] + ["IGNITION COIL", "CYLINDER HEAD", "BATTERY", "RIM",
                                                   "WATER PUMP", "TORQUE CONVERTER", "CAMSHAFT",
                                                   "MUFFLER", "SPARK PLUG", "RADIATOR"]
    groups = class_groups(classes, seed=0)
    flat = [c for g in groups for c in g]
    assert len(groups) == 10 and sorted(flat) == sorted(classes)


# ---- adapter -----------------------------------------------------------------------
def test_adapter_starts_as_plain_clip():
    x = unit(np.random.default_rng(0).normal(size=(20, 32)))
    out = apply_adapter(ResidualAdapter(32, 16, ratio=0.8), x)
    assert np.allclose(out, x, atol=1e-6)


def test_adapter_training_keeps_unit_vectors_and_separates_classes():
    rng = np.random.default_rng(0)
    centres = unit(rng.normal(size=(3, 32)))
    lab = np.repeat(np.array(["A", "B", "C"]), 40)
    x = unit(centres[np.repeat(np.arange(3), 40)] + 0.8 * rng.normal(size=(120, 32)))
    model = train_adapter(x, lab, ratio=0.8, epochs=30, hidden=32, scale=10.0)
    z = apply_adapter(model, x)
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)
    _, ids = search(z, z, 2)
    before = recall(lab, lab, search(x, x, 2)[1][:, 1:])["R@1"]
    after = recall(lab, lab, ids[:, 1:])["R@1"]      # nearest OTHER sample
    assert after >= before


# ---- senior rules -----------------------------------------------------------------
def test_senior_score_formula():
    assert abs(senior_score(1.0) - 0.75) < 1e-12        # identical images
    assert abs(senior_score(0.0) - 0.25) < 1e-12        # unrelated (cosine 0)


def test_senior_no_match_cutoff_is_a_very_low_cosine():
    # 0.75 / (1 + 2 - 2c) = 0.35  ->  c = 0.4286. CLIP cosines between any two part
    # photos are almost always higher, so "no match" never fires.
    c = (3 - 0.75 / NO_MATCH_THRESHOLD) / 2
    assert abs(c - 0.4286) < 1e-4
    assert senior_score(c + 1e-6) > NO_MATCH_THRESHOLD > senior_score(c - 1e-6)


def test_senior_validator_rejects_every_dataset_image():
    assert rejected_by_validator(Image.new("RGB", (224, 224))) is True     # every Kaggle image
    assert rejected_by_validator(Image.new("RGB", (640, 480))) is False


# ---- YOLO crop box and the made-up catalogue (step 15) ----------------------------------
def test_square_crop_box_is_square_inside_and_covers_the_part():
    from car_part_retrieval.part_detector import square_crop_box
    for (x0, y0, x1, y1, w, h) in [(100, 50, 200, 120, 640, 480), (0, 0, 30, 300, 640, 480),
                                   (600, 400, 640, 480, 640, 480)]:
        left, t, r, b = square_crop_box(x0, y0, x1, y1, w, h)
        assert abs((r - left) - (b - t)) <= 1                       # square
        assert 0 <= left and 0 <= t and r <= w and b <= h          # inside the photo
        if max(x1 - x0, y1 - y0) * 1.1 <= min(w, h):            # part fits: it is fully inside
            assert left <= x0 + 1 and t <= y0 + 1 and r >= x1 - 1 and b >= y1 - 1


def _step15():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "code" / "scripts" / "15_photo_label_test.py"
    spec = importlib.util.spec_from_file_location("step15", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_made_up_catalogue_has_4_unique_numbers_per_class():
    from car_part_retrieval.hybrid_decision import fold
    cat = _step15().make_catalogue([f"CLASS {i}" for i in range(50)])
    assert len(cat) == 200 and (cat.groupby("category").size() == 4).all()
    assert cat["part_number"].map(fold).nunique() == 200        # unique even after OCR folding


def test_bosch_style_numbers_are_printed_with_spaces():
    assert _step15().printed("0986424720") == "0 986 424 720"
    assert _step15().printed("90915-YZZD2") == "90915-YZZD2"


# ---- standalone runner (so the file works without pytest) ----------------------------
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {t.__name__}: {e!r}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
