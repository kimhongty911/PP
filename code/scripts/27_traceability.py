"""STEP 27 - Which code and which tests belong to each requirement (docs/TRACEABILITY.md).

Source of the requirements: docs/requirements.csv. Source of the test results: outputs/tests/requirements.json,
written by every test run (tests/conftest.py). A test says itself what it checks: @pytest.mark.req("FR-01").
Also writes the table of the functional requirements into docs/REQUIREMENTS.md.

Run after the tests:  python scripts/27_traceability.py
Stops with an error when a requirement has no test, or when a test for it failed.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
RESULTS = ROOT / "outputs" / "tests" / "requirements.json"
START, END = "<!-- table:start -->", "<!-- table:end -->"


def tests_by_requirement():
    """{requirement: [(test file, test function, outcome)]} of the tests that still exist."""
    found = defaultdict(list)
    texts = {}
    for name, r in json.loads(RESULTS.read_text(encoding="utf-8")).items():
        file, function = name.split("::", 1)
        function = function.split("[")[0]
        if file not in texts:
            texts[file] = (ROOT / file).read_text(encoding="utf-8") if (ROOT / file).exists() else ""
        if f"def {function}(" in texts[file]:
            for i in r["requirements"]:
                found[i].append((file, function, r["outcome"]))
    return found


def link(path):
    return f"[{path}](../{path})"


def put(page, table):
    """Replace what is between the two marks of a page."""
    text = page.read_text(encoding="utf-8")
    page.write_text(f"{text[:text.index(START) + len(START)]}\n{table}\n{text[text.index(END):]}", encoding="utf-8", newline="\n")


def main():
    with (DOCS / "requirements.csv").open(encoding="utf-8", newline="") as f:
        requirements = list(csv.DictReader(f))
    tests = tests_by_requirement()
    functional = [r for r in requirements if r["id"].startswith("FR")]
    put(DOCS / "REQUIREMENTS.md", "\n".join(
        ["| ID | Requirement | Priority | User |", "|---|---|---|---|"]
        + [f"| {r['id']} | **{r['name']}.** {r['statement']} | {r['priority']} | {r['user']} |" for r in functional]))

    rows, problems = [], []
    for r in requirements:
        mine = tests[r["id"]]
        results = Counter(outcome for *_, outcome in mine)
        if not mine or set(results) - {"passed"}:
            problems.append(f"{r['id']} {r['name']}: {dict(results) or 'no test'}")
        files = Counter(file for file, *_ in mine)
        rows.append(f"| {r['id']} | {r['name']} | {r['priority']} | {'<br>'.join(link(w.strip()) for w in r['where'].split(';'))} "
                    f"| {'<br>'.join(f'{link(f)}: {n}' for f, n in sorted(files.items()))} "
                    f"| {results['passed']} of {len(mine)} passed | {r['proof']} |")
    wrong = [w.strip() for r in requirements for w in r["where"].split(";") if not (ROOT / w.strip()).exists()]
    when = datetime.fromtimestamp(RESULTS.stat().st_mtime).strftime("%d.%m.%Y")
    done = len(requirements) - len(problems)
    put(DOCS / "TRACEABILITY.md", "\n".join([
        f"Last test run: {when}. **{done} of {len(requirements)} requirements are built, and all their automatic tests pass.**",
        "Two goals need more than automatic tests: NFR-02 is measured with photos (partly met) and NFR-04 with people (not done yet).",
        "See the measured results in [NONFUNCTIONAL_REQUIREMENTS.md](NONFUNCTIONAL_REQUIREMENTS.md).", "",
        "| ID | Requirement | Priority | Built in | Automatic tests | Result | Other proof |", "|---|---|---|---|---|---|---|",
        *rows]))
    print(f"{done} of {len(requirements)} requirements have tests and all of them pass")
    for p in problems + [f"file does not exist: {w}" for w in wrong]:
        print("  PROBLEM:", p)
    return 1 if problems or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
