"""Unit tests for the typed text search (car_part_retrieval/typed_search.py). No BGE-M3 needed: the meaning
scores are given by hand.

They pin the rules: a part number beats meaning, a close number is a "did you mean",
BGE-M3 answers only above its own No Match line, and parts the shop does not have are
never answered by number.

Run either way:
    pytest                            # from the project root (car-part-retrieval)
    python tests/test_typed_search.py  # no pytest needed; prints PASS/FAIL
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np

from car_part_retrieval.typed_search import combine, label_words, ocr_slip, row_text, text_layers

NUMBERS = ["0 986 424 720", "90915-YZZD2", "BKR6EIX"]


def test_row_text_has_type_name_brand_and_number():
    r = {"category": "BRAKE PAD", "name": "Ceramic Brake Pad Set", "brand": "Brennwerk",
         "description": "Quiet pads.", "part_number": "0 986 424 720"}
    text = row_text(r)
    for bit in ("Brake Pad", "Ceramic Brake Pad Set", "Brennwerk", "Quiet pads.", "0 986 424 720"):
        assert bit in text, bit


def test_ocr_slip_is_repeatable_and_changes_one_thing():
    a = [ocr_slip("90915-YZZD2", np.random.default_rng(3)) for _ in range(2)]
    assert a[0] == a[1]
    rng = np.random.default_rng(0)
    for pn in NUMBERS * 20:
        s = ocr_slip(pn, rng)
        assert s != pn and abs(len(s) - len(pn)) <= 1


def test_exact_number_beats_meaning():
    sims = np.array([0.10, 0.95, 0.20])                     # meaning points at row 1 ...
    a = combine(text_layers("bosch 0986424720 pads", NUMBERS, sims), t=0.5)
    assert (a.status, a.route, a.rows[0]) == ("MATCH", "exact part number", 0)   # ... the number wins


def test_lookalike_slip_is_still_exact():
    a = combine(text_layers("BKR6E1X", NUMBERS), t=0.5)    # I read as 1
    assert (a.route, a.rows[0]) == ("exact part number", 2)


def test_close_number_is_a_did_you_mean():
    a = combine(text_layers("90915-YZD2", NUMBERS), t=0.5)  # one character dropped
    assert (a.status, a.route, a.rows[0]) == ("MATCH", "close part number", 1)
    assert "did you mean" in a.message


def test_meaning_answers_only_above_the_line():
    sims = np.array([0.20, 0.70, 0.40])
    L = text_layers("plaquettes de frein", NUMBERS, sims)
    assert combine(L, t=0.60).rows[0] == 1 and combine(L, t=0.60).route == "meaning (BGE-M3)"
    assert combine(L, t=0.80).status == "NO MATCH"


def test_parts_not_in_stock_are_never_answered_by_number():
    visible = np.array([True, False, True])                 # the shop does not have row 1
    sims = np.array([0.30, 0.99, 0.35])
    L = text_layers("90915-YZZD2", NUMBERS, sims, visible)
    assert not L.exact and not L.close and 1 not in L.meaning
    assert combine(L, t=0.60).status == "NO MATCH"


def test_a_label_with_almost_no_text_is_not_searched():
    assert label_words(["SPARK PLUG", "NGK"]) == "SPARK PLUG NGK"
    assert label_words([]) == label_words(["-", "7."]) == ""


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
