"""Checks for the synthetic shop catalogue (scripts/16_make_shop_catalogue.py).

Run either way:
    pytest                          # from the project root (car-part-retrieval)
    python tests/test_shop_catalogue.py  # no pytest needed; prints PASS/FAIL
"""
import importlib.util
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

import pandas as pd

from car_part_retrieval.config import CATALOGUE
from car_part_retrieval.hybrid_decision import match_part_numbers

_spec = importlib.util.spec_from_file_location("make_catalogue", CODE / "scripts" / "16_make_shop_catalogue.py")
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def test_build_is_repeatable_and_keeps_every_rule():
    a, b = mc.build(), mc.build()
    assert a.equals(b)
    mc.check(a, sorted(mc.PARTS))


def test_saved_catalogue_matches_the_script():
    saved = pd.read_csv(CATALOGUE / "shop_catalogue.csv")
    built = mc.build()
    assert list(saved.part_number) == list(built.part_number)
    assert (saved.price_usd.round(2) == built.price_usd.round(2)).all()


def test_label_test_numbers_are_in_the_catalogue():
    labels = pd.read_csv(CATALOGUE / "made_up_part_numbers.csv", dtype=str)
    cat = mc.build()
    assert set(labels.part_number) == set(cat.part_number)
    same = labels.merge(cat, on="part_number")
    assert (same.category_x == same.category_y).all()


def test_ocr_text_finds_a_catalogue_number():
    cat = mc.build()
    pn = cat.part_number[1]                                   # Bosch style, printed with spaces
    printed = f"{pn[0]} {pn[1:4]} {pn[4:7]} {pn[7:]}"
    hits = match_part_numbers(["DEMOBRAND", printed], cat.part_number)
    assert hits and hits[0].part_number == pn


# ---- standalone runner (so the file works without pytest) --------------------
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
