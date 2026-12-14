"""Unit tests for the part-number helpers and the No Match rule.

These cover three items the Progress 4 report lists as deliverables:
  - part-number normaliser
  - part-number regex / candidate extraction
  - text_match / No Match behaviour (here: the is_no_match threshold rule)

Run either way:
    pytest                      # from the project root (car-part-retrieval)
    python tests/test_utils.py  # no pytest needed; prints PASS/FAIL
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.no_match import is_no_match, load_threshold
from src.utils import normalize_part_number, part_candidates


# ---- normalize_part_number ---------------------------------------------------
def test_normalize_removes_spaces_dashes_and_uppercases():
    assert normalize_part_number("ex-bp 10001") == "EXBP10001"
    assert normalize_part_number("EX-OF-20002") == "EXOF20002"
    assert normalize_part_number("  a.b/c  ") == "ABC"


def test_normalize_is_idempotent():
    once = normalize_part_number("ex-bp 10001")
    assert normalize_part_number(once) == once


# ---- part_candidates ---------------------------------------------------------
def test_part_candidates_finds_a_real_code():
    assert "EX-BP-10001" in part_candidates(["Front brake pad EX-BP-10001"])


def test_part_candidates_ignores_plain_words():
    # no digits -> not a part-number candidate
    assert part_candidates(["HELLO WORLD brake pad"]) == []


def test_part_candidates_dedupes_and_sorts():
    assert part_candidates(["AB123", "ab123", "ZZ999"]) == ["AB123", "ZZ999"]


def test_part_candidates_documents_the_known_false_alarm():
    # "0.100" matches the pattern and has a digit, so it is still returned today.
    # This is the false alarm noted in the report; the stricter filter in step 5
    # (9.4) is meant to drop it. Pinning the current behaviour makes that change
    # visible when it lands.
    assert part_candidates(["0.100"]) == ["0.100"]


# ---- is_no_match -------------------------------------------------------------
def test_is_no_match_rejects_low_scores():
    assert is_no_match(0.30, t=0.92) is True


def test_is_no_match_accepts_high_scores():
    assert is_no_match(0.99, t=0.92) is False


def test_is_no_match_accepts_exactly_at_threshold():
    # rule is score < t, so a score equal to t is accepted (not a No Match)
    assert is_no_match(0.92, t=0.92) is False


def test_load_threshold_matches_config_yaml():
    import yaml
    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert load_threshold() == float(cfg["no_match_threshold"])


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
            print(f"FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
