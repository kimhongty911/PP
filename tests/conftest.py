"""For all tests: each result is written down with the requirements it checks.

    @pytest.mark.req("FR-01", "NFR-07")

outputs/tests/requirements.json is the source of the traceability table (docs/TRACEABILITY.md).
"""
import json
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "webapp")]
RESULTS = ROOT / "outputs" / "tests" / "requirements.json"
_seen = {}
# GitHub runs only the small set of requirements-ci.txt: the tests of the adapter need PyTorch
collect_ignore = [] if find_spec("torch") else ["test_evaluation.py"]


def pytest_collection_modifyitems(items):
    for item in items:
        ids = [i for mark in item.iter_markers("req") for i in mark.args]
        item.user_properties.append(("req", sorted(set(ids))))


def pytest_runtest_logreport(report):
    """With -n (several workers) this runs in the main process, which sees every report."""
    if report.when == "call" or report.outcome != "passed":
        ids = dict(report.user_properties).get("req", [])
        _seen[report.nodeid] = {"outcome": report.outcome, "requirements": ids, "seconds": round(report.duration, 3)}


def pytest_sessionfinish(session):
    if hasattr(session.config, "workerinput") or not _seen:
        return
    old = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(dict(sorted((old | _seen).items())), indent=1), encoding="utf-8")
