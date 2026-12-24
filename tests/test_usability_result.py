"""The score of the usability test (scripts/26_usability_result.py) with made-up answers. The answers of real
people are only in docs/evidence/usability_answers.csv."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("step26", Path(__file__).parents[1] / "code" / "scripts" / "26_usability_result.py")
step26 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step26)


def person(answers, tasks="yes", name="P1", **more):
    return {"person": name, "kind": "customer", "comment": "", **dict.fromkeys(step26.TASKS, ""),
            **{t: tasks for t in step26.TASKS[:6]}, **{f"q{i}": str(a) for i, a in enumerate(answers, 1)}, **more}


@pytest.mark.parametrize("answers, score", [
    ([3] * 10, 50), ([5, 1] * 5, 100), ([1, 5] * 5, 0), ([4, 2] * 5, 75), ([5, 1, 5, 1, 5, 1, 5, 1, 5, 2], 97.5)])
def test_sus_score(answers, score):
    assert step26.sus(person(answers)) == score


def test_result_counts_tasks_and_compares_with_the_goals():
    good = step26.result([person([5, 1] * 5), person([5, 1] * 5, tasks="problems", name="P2")])
    assert "**2 people.** Mean SUS score **100.0**" in good and "Finished tasks: **100%**" in good and "is **reached**" in good
    assert "| T1 | 2 | 2 | 1 | 0 |" in good and "| S1 |" not in good
    bad = step26.result([person([5, 1] * 5, T1="no", T2="no")])
    assert "Finished tasks: **67%**" in bad and "not reached yet" in bad


def test_wrong_input_is_not_counted_silently():
    with pytest.raises(ValueError, match="question 1 must be 1 to 5"):
        step26.result([person([7] + [1] * 9)])
    with pytest.raises(ValueError, match="write yes, problems or no"):
        step26.result([person([5, 1] * 5, T3="maybe")])


def test_no_answers_give_no_result():
    assert step26.result([]) == "No results yet."
