"""Unit tests for the hybrid decision (src/fusion.py), the photo tips (src/quality.py)
and the senior project's part-number regex (src/senior_rules.py).

They pin the promises of the first deck ("Hybrid Retrieval": exact part number first,
No Match asks for a clearer image) and the senior weaknesses we claim to fix.

Run either way:
    pytest                       # from the project root (car-part-retrieval)
    python tests/test_fusion.py  # no pytest needed; prints PASS/FAIL
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from src.fusion import decide, fold, match_part_numbers
from src.quality import photo_tips
from src.senior_rules import senior_extract_part_number

CATALOGUE = ["EX-BP-10001", "EX-OF-20002", "W712/80", "0986424720", "90915-YZZD2"]
TYPES = {"EX-BP-10001": "BRAKE PAD", "EX-OF-20002": "OIL FILTER", "W712/80": "OIL FILTER",
         "0986424720": "BRAKE PAD", "90915-YZZD2": "OIL FILTER"}
T = 0.83   # adapter_threshold in config.yaml


# ---- text matching ----------------------------------------------------------------
def test_fold_removes_format_and_ocr_lookalikes():
    assert fold("ex-bp 10001") == "EX8P10001"
    assert fold("EX-0F-2OOO2") == fold("EX-OF-20002")


def test_exact_hit_survives_ocr_lookalike_letters():
    hits = match_part_numbers(["Filter EX-0F-2OOO2 made in Japan"], CATALOGUE)
    assert [(h.part_number, h.kind) for h in hits] == [("EX-OF-20002", "exact")]


def test_exact_hit_when_ocr_splits_the_number():
    hits = match_part_numbers(["MANN W 712/80"], CATALOGUE)
    assert [(h.part_number, h.kind) for h in hits] == [("W712/80", "exact")]
    hits = match_part_numbers(["BOSCH 0 986 424 720"], CATALOGUE)
    assert [(h.part_number, h.kind) for h in hits] == [("0986424720", "exact")]


def test_longer_printed_number_is_not_an_exact_hit():
    # 'EX-BP-100012' is a different part; it may only be a close hint, never exact
    hits = match_part_numbers(["EX-BP-100012"], CATALOGUE)
    assert all(h.kind != "exact" for h in hits)


def test_no_text_no_hits():
    assert match_part_numbers([], CATALOGUE) == []
    assert match_part_numbers(["MADE IN JAPAN"], CATALOGUE) == []


# ---- decision order ------------------------------------------------------------------
def test_exact_part_number_beats_a_lookalike_photo():
    # Senior: final = 0.75 * image + 0.25 * catalogue, so this photo would win.
    # Ours: the number read from the label wins, and a human check is asked for.
    image_top = [("BRAKE CALIPER", 0.95), ("BRAKE ROTOR", 0.90)]
    hits = match_part_numbers(["EX-BP-10001"], CATALOGUE)
    d = decide(image_top, T, hits, TYPES)
    assert (d.status, d.answer, d.route) == ("MATCH", "EX-BP-10001", "exact part number")
    assert d.needs_check is True


def test_exact_part_number_with_agreeing_photo_needs_no_check():
    image_top = [("BRAKE PAD", 0.91), ("BRAKE CALIPER", 0.80)]
    d = decide(image_top, T, match_part_numbers(["EX-BP-10001"], CATALOGUE), TYPES)
    assert (d.status, d.answer, d.needs_check) == ("MATCH", "EX-BP-10001", False)


def test_exact_part_number_works_on_a_blurry_photo():
    # image score far below t: the label alone is enough
    d = decide([("SPOILER", 0.40)], T, match_part_numbers(["EX-BP-10001"], CATALOGUE), TYPES)
    assert (d.status, d.answer) == ("MATCH", "EX-BP-10001")


def test_close_number_needs_the_photo_to_agree():
    hits = match_part_numbers(["0986424729"], CATALOGUE)       # one OCR slip
    assert hits and hits[0].kind == "close" and hits[0].part_number == "0986424720"
    agree = decide([("BRAKE PAD", 0.70)], T, hits, TYPES)
    assert (agree.status, agree.route) == ("MATCH", "close part number + image")
    disagree = decide([("SPOILER", 0.70)], T, hits, TYPES)
    assert disagree.status == "NO MATCH"
    assert "0986424720" in disagree.hints


def test_image_only_match_and_no_match():
    ok = decide([("BATTERY", 0.95)], T)
    assert (ok.status, ok.answer, ok.route) == ("MATCH", "BATTERY", "image")
    low = decide([("SPARK PLUG", 0.55)], T)
    assert (low.status, low.answer) == ("NO MATCH", None)
    assert "retake" in low.message.lower()


def test_score_exactly_at_threshold_is_a_match():
    assert decide([("BATTERY", T)], T).status == "MATCH"


# ---- senior regex (why we match against the catalogue instead) ------------------------
def test_senior_regex_misses_common_real_formats():
    for real in ["0 986 424 720", "90915-YZZD2", "BKR6EIX", "K20TT", "15400-PLM-A02"]:
        assert senior_extract_part_number(real) is None, real
    assert senior_extract_part_number("W712/80") == "W712/80"


def test_catalogue_matching_finds_the_formats_the_regex_misses():
    cat = ["0986424720", "90915-YZZD2", "BKR6EIX", "K20TT", "15400-PLM-A02"]
    for real in ["0 986 424 720", "90915-YZZD2", "BKR6EIX", "K20TT", "15400-PLM-A02"]:
        hits = match_part_numbers([real], cat)
        assert hits and hits[0].kind == "exact", real


# ---- photo tips (advice only, never blocking) ------------------------------------------
def test_tips_for_dark_and_small_photos():
    dark = Image.new("RGB", (224, 224), (20, 20, 20))
    assert any("dark" in t for t in photo_tips(dark))
    small = Image.fromarray(np.random.default_rng(0).integers(0, 256, (100, 100, 3), dtype=np.uint8))
    assert any("small" in t for t in photo_tips(small))


def test_no_tips_for_a_sharp_well_lit_photo():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    assert photo_tips(img) == []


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
