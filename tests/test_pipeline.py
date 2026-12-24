"""The release pipeline, tried for real: build a zip, start it on DEV, then try to release a broken version.

Uses the stand-in models, its own var folder and its own port, so it never touches the real systems.
"""
import socket
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

import pipeline
from backend.database import Database

req = pytest.mark.req


@pytest.fixture
def dev(tmp_path, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for key, value in {"VAR_DIR": tmp_path / "var", "PORT": port, "FAKE_MODELS": "true"}.items():
        monkeypatch.setenv(f"CPF_{key}", str(value))
    monkeypatch.setattr(pipeline, "HISTORY", tmp_path / "runs.csv")
    server = pipeline.Server("dev")
    yield server
    server.stop()


def changed_copy(source, target, name, change):
    """The same build with one file changed (and the right check sum, like a real build)."""
    import hashlib
    import json
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        info = json.loads(old.read("BUILD.json"))
        for item in old.namelist():
            if item in (name, "BUILD.json"):
                continue
            new.writestr(item, old.read(item))
        data = change.encode()
        info["files"][name] = hashlib.sha256(data).hexdigest()
        new.writestr(name, data)
        new.writestr("BUILD.json", json.dumps(info))
    return target


def small_build(folder):
    """A build without models. The Amazon catalogue is not on GitHub: there the small test shop goes in instead."""
    build, name = pipeline.make_build(folder, with_models=False), "data/catalogue/real_shop_catalogue.csv"
    if (pipeline.ROOT / name).exists():
        return build
    shop = (pipeline.ROOT / "tests/small_shop.csv").read_text(encoding="utf-8")
    (folder / "with_shop").mkdir()
    return changed_copy(build, folder / "with_shop" / build.name, name, shop)


def parts(server):
    with Database(server.settings.db_path).reading() as conn:
        return conn.execute("SELECT COUNT(*) FROM part").fetchone()[0]


@req("NFR-11", "NFR-08", "FR-22")
def test_release_and_going_back_when_the_new_version_is_broken(dev, tmp_path):
    good = small_build(tmp_path / "builds")
    assert "smoke checks right" in pipeline.release("dev", good, keep=True)
    assert dev.current()["build"] in good.name and parts(dev) > 0
    assert dev.get("/healthz")[0] == 200

    # a new version whose database upgrade deletes data and then crashes
    broken = changed_copy(good, tmp_path / "builds" / "car-part-finder-1.0.0-broken.zip",
                          "webapp/backend/migrations/900_bad.sql", "DELETE FROM part; INSERT INTO nothing VALUES (1);")
    with pytest.raises(pipeline.StepFailed, match="went back to"):
        pipeline.release("dev", broken)
    assert dev.current()["build"] in good.name and parts(dev) > 0
    assert dev.get("/healthz")[0] == 200                                      # the old version runs again

    # a new version that starts, but gives wrong answers: only the smoke test can see it
    wrong = changed_copy(good, tmp_path / "builds" / "car-part-finder-1.0.0-wrong.zip", "webapp/backend/pages.py",
                         (pipeline.ROOT / "webapp/backend/pages.py").read_text(encoding="utf-8").replace("raise HTTPException(401)", "return {'role': 'admin', 'csrf_token': '', 'username': ''}"))
    with pytest.raises(pipeline.StepFailed, match="staff pages are closed.*went back to"):
        pipeline.release("dev", wrong)
    assert dev.get("/staff")[0] == 401


@req("NFR-11")
def test_damaged_build_is_refused(dev, tmp_path):
    good = pipeline.make_build(tmp_path / "builds", with_models=False)
    damaged = tmp_path / "builds" / "car-part-finder-1.0.0-damaged.zip"
    with zipfile.ZipFile(good) as old, zipfile.ZipFile(damaged, "w") as new:
        for item in old.namelist():
            new.writestr(item, old.read(item) + (b" " if item == "webapp/backend/app.py" else b""))
    with pytest.raises(pipeline.StepFailed, match="damaged files.*webapp/backend/app.py"):
        pipeline.release("dev", damaged)
    assert not dev.settings.db_path.exists()


@req("NFR-11")
def test_prod_needs_a_person_and_a_build_that_passed_uat(dev, monkeypatch):
    with pytest.raises(pipeline.StepFailed, match="needs a person"):
        pipeline.run_pipeline("prod")
    with pytest.raises(pipeline.StepFailed, match="no build has passed UAT"):
        pipeline.run_pipeline("prod", approved_by="Dara")
    assert "0 of 1 runs passed" in pipeline.history() and "FAILED at approval" in pipeline.history()

    # a system that a person starts by hand must end with its window, else it goes on unseen and keeps its memory
    seen, ended = {}, type("Ended", (), {"poll": lambda self: 0})()
    monkeypatch.setattr(pipeline.Server, "start", lambda self, folder, **options: seen.update(options) or ended)
    monkeypatch.setattr(pipeline.Server, "manage", lambda self, folder, *args, **options: None)
    monkeypatch.setattr(pipeline.webbrowser, "open", lambda url: seen.update(url=url))
    pipeline.start("dev")
    assert seen == {"own_window": True, "url": dev.url}


@req("NFR-09")
def test_failed_check_stops_the_run_and_is_written_down(dev, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "tests", lambda: "all fine")
    monkeypatch.setattr(pipeline, "browser_tests", lambda: "all fine")

    def bad():
        raise pipeline.StepFailed("1 finding")
    monkeypatch.setattr(pipeline, "lint", bad)
    with pytest.raises(SystemExit, match="1 finding"):
        pipeline.main(["--to", "dev"])
    text = pipeline.HISTORY.read_text(encoding="utf-8")
    assert "FAILED" in text and "build" not in [x.split(",")[2] for x in text.splitlines()[1:]]
    monkeypatch.setattr(pipeline, "lint", lambda: "fine")
    monkeypatch.setattr(pipeline, "make_build", lambda folder: pipeline.ROOT / "pyproject.toml")
    pipeline.main([])
    pipeline.main(["--history"])
    assert "1 of 2 runs passed (50%)" in pipeline.history()

    run, together = pipeline.Run(), threading.Barrier(3)        # the three checks can end at the same moment

    def write(step):
        together.wait()
        run.write(step, "passed", 0, "")
    for n in range(30):
        monkeypatch.setattr(pipeline, "HISTORY", tmp_path / f"together_{n}.csv")
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(write, ("lint", "tests", "browser tests")))
        lines = pipeline.HISTORY.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 4 and [x.startswith("run,") for x in lines] == [True, False, False, False]
