"""STEP 26 - Result of the usability test: SUS score and finished tasks (docs/USABILITY_TEST.md).

Reads docs/evidence/usability_answers.csv, one line for each real person:
  person   P1, P2, ... (no names)          kind   customer or shop
  T1..T6   yes / problems / no             S1, S2 only for shop people, else empty
  q1..q10  1 (I do not agree at all) to 5 (I fully agree)
and writes the result into docs/USABILITY_TEST.md between the two result marks.
The questions and the score are from J. Brooke, "SUS: a quick and dirty usability scale" (1996).

Run:  python scripts/26_usability_result.py
"""
import csv
import statistics
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"
ANSWERS = DOCS / "evidence" / "usability_answers.csv"
PAGE = DOCS / "USABILITY_TEST.md"
START, END = "<!-- result:start -->", "<!-- result:end -->"
TASKS = ["T1", "T2", "T3", "T4", "T5", "T6", "S1", "S2"]
FINISHED = {"yes", "problems"}
SUS_GOAL, TASK_GOAL = 85, 0.90


def sus(person):
    """0 to 100: odd questions count answer - 1, even questions 5 - answer, all times 2.5."""
    total = 0
    for n in range(1, 11):
        answer = int(person[f"q{n}"])
        if not 1 <= answer <= 5:
            raise ValueError(f"{person['person']}: question {n} must be 1 to 5, not {answer}")
        total += answer - 1 if n % 2 else 5 - answer
    return total * 2.5


def result(people):
    """The text for the document."""
    if not people:
        return "No results yet."
    scores = [sus(p) for p in people]
    lines = [f"**{len(people)} people.** Mean SUS score **{statistics.mean(scores):.1f}** "
             f"(goal {SUS_GOAL}; lowest {min(scores):g}, highest {max(scores):g}).", "",
             "| Task | People | Finished | With problems | Not finished |", "|---|---|---|---|---|"]
    done = tried = 0
    for task in TASKS:
        marks = [p[task].strip().lower() for p in people if p[task].strip()]
        if unknown := set(marks) - FINISHED - {"no"}:
            raise ValueError(f"{task}: write yes, problems or no, not {sorted(unknown)}")
        if marks:
            done, tried = done + sum(m in FINISHED for m in marks), tried + len(marks)
            lines.append(f"| {task} | {len(marks)} | {sum(m in FINISHED for m in marks)} | {marks.count('problems')} "
                         f"| {marks.count('no')} |")
    share = done / tried if tried else 0
    reached = statistics.mean(scores) >= SUS_GOAL and share >= TASK_GOAL
    lines += ["", f"Finished tasks: **{share:.0%}** (goal {TASK_GOAL:.0%}). "
              f"NFR-04 is **{'reached' if reached else 'not reached yet'}**.", ""]
    lines += [f"- {p['person']} ({p['kind']}, SUS {score:g}): {p['comment'].strip() or 'no comment'}"
              for p, score in zip(people, scores, strict=True)]
    return "\n".join(lines)


def main():
    with ANSWERS.open(encoding="utf-8", newline="") as f:
        text = result(list(csv.DictReader(f)))
    page = PAGE.read_text(encoding="utf-8")
    before, after = page[:page.index(START) + len(START)], page[page.index(END):]
    PAGE.write_text(f"{before}\n{text}\n{after}", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
