"""Unit tests for the hybrid decision (car_part_retrieval/hybrid_decision.py), the photo tips
(car_part_retrieval/photo_tips.py) and the senior project's part-number regex
(car_part_retrieval/senior_rules.py).

They pin the promises of the first deck ("Hybrid Retrieval": exact part number first,
No Match asks for a clearer image) and the senior weaknesses we claim to fix.

Run either way:
    pytest                       # from the project root (car-part-retrieval)
    python tests/test_hybrid_decision.py  # no pytest needed; prints PASS/FAIL
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np
from PIL import Image

from car_part_retrieval.hybrid_decision import (
    CLOSE_MIN,
    MIN_LEN,
    _spans,
    decide,
    find_part_numbers,
    fold,
    match_part_numbers,
    rank_parts,
    similarity,
)
from car_part_retrieval.photo_tips import photo_tips
from car_part_retrieval.senior_rules import senior_extract_part_number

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


def _one_by_one(lines, numbers):
    """The simple, slow way: compare every piece of text with every part number."""
    exact, close = {}, {}
    for raw, key in _spans(lines):
        for number in numbers:
            if key == fold(number):
                exact.setdefault(number, raw)
            elif len(key) >= MIN_LEN and any(c.isdigit() for c in key):
                s = similarity(fold(number), key)
                if s >= CLOSE_MIN and s > close.get(number, 0):
                    close[number] = s
    return set(exact), set(close)


def test_prepared_index_gives_the_same_answers_as_comparing_one_by_one():
    rng = np.random.default_rng(3)
    letters = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")
    numbers = ["".join(rng.choice(letters, rng.integers(5, 14))) for _ in range(300)]
    n_exact = n_close = 0
    for number in numbers[:120]:
        broken = list(number)
        broken[rng.integers(len(broken))] = str(rng.choice(letters))            # often one wrong character
        lines = ["PART NO. " + "".join(broken), "Made in 2024", number[:4] + " " + number[4:-1]]
        exact, close = find_part_numbers(lines, numbers, always_close=True)
        slow_exact, slow_close = _one_by_one(lines, numbers)
        assert {h.part_number for h in exact} == slow_exact
        assert {h.part_number for h in close} - slow_exact == slow_close - slow_exact
        n_exact, n_close = n_exact + len(exact), n_close + len(close)
    assert n_exact > 5 and n_close > 40                                          # the test really compared something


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


# ---- two limits: sure, "probably", No Match -------------------------------------------
LOW = 0.655


def test_between_the_two_limits_the_answer_is_only_probably():
    d = decide([("BATTERY", 0.75)], T, t_low=LOW)
    assert (d.status, d.answer, d.route) == ("MATCH", "BATTERY", "image, not sure")
    assert d.message.startswith("Probably BATTERY") and "0.83" in d.message
    assert decide([("BATTERY", LOW)], T, t_low=LOW).route == "image, not sure"
    assert decide([("BATTERY", T)], T, t_low=LOW).route == "image"


def test_below_the_lower_limit_there_is_no_guess():
    d = decide([("BATTERY", 0.65)], T, t_low=LOW)
    assert (d.status, d.answer) == ("NO MATCH", None)
    assert f"below {LOW:.3f}" in d.message and "retake" in d.message.lower()


def test_without_a_lower_limit_nothing_changes():
    assert decide([("BATTERY", 0.75)], T).status == "NO MATCH"


def test_the_lower_limit_does_not_weaken_the_label():
    exact = match_part_numbers(["EX-BP-10001"], CATALOGUE)
    d = decide([("SPOILER", 0.75)], T, exact, TYPES, t_low=LOW)
    assert (d.answer, d.route, d.needs_check) == ("EX-BP-10001", "exact part number", False)
    close = match_part_numbers(["0986424729"], CATALOGUE)      # one OCR slip, and the photo shows another type
    d = decide([("SPOILER", 0.75)], T, close, TYPES, t_low=LOW)
    assert (d.answer, d.route, d.needs_check, d.hints) == ("SPOILER", "image, not sure", True, ["0986424720"])


# ---- the words on the label (BGE-M3) ---------------------------------------------------
WORDS = {"t_low": LOW, "t_words": 0.605}


def test_label_words_help_a_photo_that_is_not_clear_enough():
    d = decide([("SPARK PLUG", 0.60)], T, words=("SPARK PLUG", 0.70), **WORDS)
    assert (d.status, d.answer, d.route) == ("MATCH", "SPARK PLUG", "label words + image")
    assert d.message.startswith("Probably SPARK PLUG") and "0.700" in d.message


def test_label_words_alone_decide_nothing():
    look = [("SPARK PLUG", 0.60), ("OIL FILTER", 0.59)]
    assert decide(look, T, words=("OIL FILTER", 0.90), **WORDS).status == "NO MATCH"       # the look says something else
    assert decide(look, T, words=("SPARK PLUG", 0.60), **WORDS).status == "NO MATCH"       # words below their limit
    assert decide(look, T, words=None, **WORDS).status == "NO MATCH"
    assert decide([("SPARK PLUG", 0.60)], T, words=("SPARK PLUG", 0.70)).status == "NO MATCH"   # no limit is given


def test_label_words_never_change_a_stronger_answer():
    d = decide([("BATTERY", 0.95)], T, words=("RIM", 0.99), **WORDS)
    assert (d.answer, d.route, d.needs_check) == ("BATTERY", "image", False)
    exact = match_part_numbers(["EX-BP-10001"], CATALOGUE)
    assert decide([("SPOILER", 0.60)], T, exact, TYPES, words=("SPOILER", 0.99), **WORDS).answer == "EX-BP-10001"


# ---- which parts of the type come first ------------------------------------------------
def test_the_most_similar_photo_comes_first():
    assert rank_parts([0.50, 0.80, 0.60], popular=[900, 5, 10]) == [1, 2, 0]


def test_photo_and_label_words_count_the_same():
    assert rank_parts([0.80, 0.70, 0.60], words=[0.30, 0.55, 0.40]) == [1, 0, 2]


def test_ratings_decide_only_between_equal_parts():
    nothing_known = [float("nan")] * 3
    assert rank_parts(nothing_known, popular=[10, 900, 50]) == [1, 2, 0]
    assert rank_parts([0.7, 0.7, 0.9], popular=[1, 2, 0]) == [2, 1, 0]
    assert rank_parts([]) == []


def test_a_part_without_a_photo_is_not_put_last():
    assert rank_parts([0.90, float("nan"), 0.50]) == [0, 1, 2]


def test_no_photo_result_is_no_match():
    assert decide([], T, t_low=LOW).status == "NO MATCH"


def test_the_measured_limits_are_in_the_config():
    from car_part_retrieval.no_match import load_config
    cfg = load_config()
    assert 0.5 < cfg["real_photo_threshold_vitl14"] < 0.815        # below the strict limit of this model
    assert 0.5 < cfg["real_photo_threshold_original"] < cfg["adapter_threshold"]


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


def test_a_crop_never_gives_a_sure_answer():
    top = [("RIM", 0.9), ("BRAKE ROTOR", 0.5)]
    assert decide(top, 0.8, t_low=0.65).route == "image"
    dec = decide(top, 0.8, t_low=0.65, cropped=True)
    assert dec.route == "image, not sure" and "only this part of the photo was searched" in dec.message
    assert decide([("RIM", 0.6)], 0.8, t_low=0.65, cropped=True).status == "NO MATCH"
