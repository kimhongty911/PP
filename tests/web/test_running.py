"""Running the system: health, metrics, alerts, settings of each environment, command line, crashes."""
import json
import logging
import re
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from backend import __version__, manage, monitoring
from backend.app import create_app
from backend.database import MIGRATIONS, Database, list_backups
from backend.engines import Engines
from backend.monitoring import RULES, Metrics, Rule, Watchdog, percentile
from backend.settings import ENVIRONMENTS, load_settings

from .conftest import PASSWORD, SignedIn, one, png, rows

req = pytest.mark.req


@pytest.fixture(autouse=True)
def enough_disk_space(monkeypatch):
    """The disk of this computer must not decide a test."""
    monkeypatch.setattr(monitoring.shutil, "disk_usage", lambda path: type("Disk", (), {"free": 5e10}))


# ---------------------------------------------------------------- health and metrics
@req("FR-21")
def test_health_ready_and_metrics(client):
    newest = max(int(f.name[:3]) for f in MIGRATIONS.glob("*.sql"))
    assert client.get("/healthz").json() == {"status": "ok", "version": __version__, "env": "dev",
                                             "database_version": newest}
    client.app.state.engines.warm_up()
    assert client.get("/readyz").json() == {"ready": True, "models": {"photo": True, "label": True, "text": True}}
    client.get("/search/text?q=PH4967")
    text = client.get("/metrics").text
    assert 'cpf_requests_total{route="text search",status="303"} 1' in text and "cpf_uptime_seconds" in text


@req("FR-21")
def test_not_ready_while_a_model_is_missing(settings, db):
    engines = Engines({"photo": lambda: 1 / 0, "label": object, "text": object})
    with TestClient(create_app(settings, engines), raise_server_exceptions=False) as c:
        r = c.get("/readyz")
        assert r.status_code == 503 and r.json()["models"]["photo"] is False
        assert c.get("/parts").status_code == 200                               # the catalogue still works


@req("FR-21")
def test_only_this_computer_reads_the_metrics(settings, db):
    with TestClient(create_app(settings), client=("192.168.1.50", 5000)) as c:
        assert c.get("/metrics").status_code == 403 and c.get("/healthz").status_code == 200


# ---------------------------------------------------------------- a crash
@req("NFR-08", "FR-21")
def test_crash_gives_a_friendly_page_a_log_line_and_an_alert(settings, db, caplog):
    app = create_app(settings)
    with TestClient(app) as c, caplog.at_level(logging.ERROR, "backend"):
        logging.getLogger("backend").propagate = True
        app.state.search.by_text = lambda text: 1 / 0
        for _ in range(3):
            page = c.get("/search/text?q=PH4967")
        assert page.status_code == 500 and "Something went wrong on our side" in page.text
        assert "ZeroDivisionError" not in page.text                             # no secrets for the visitor
        assert "ZeroDivisionError" in caplog.text
        assert c.get("/api/v1/search/text?q=PH4967").json()["error"] == "Something went wrong on our side"
        app.state.watchdog.run_once()
        SignedIn(c, "dara")
        assert "of the last" in c.get("/staff").text and "requests failed" in c.get("/staff/alerts.json").json()[0]["message"]


@req("NFR-08")
def test_even_a_lost_database_gives_an_answer(settings, db):
    app = create_app(settings)
    with TestClient(app) as c:
        app.state.db.path = settings.folder / "nothing-here" / "parts.db"
        page = c.get("/parts")
        assert page.status_code == 500 and "went wrong" in page.text
        page = c.get("/parts", cookies={"cpf_session": "somebody who was signed in"})
        assert page.status_code == 500 and "went wrong" in page.text


@req("FR-21")
def test_log_lines_are_json_with_a_request_id(client, settings):
    asked = client.get("/help").headers["x-request-id"]
    lines = [json.loads(x) for x in settings.log_path.read_text(encoding="utf-8").splitlines()]
    mine = next(x for x in lines if x.get("request_id") == asked)
    assert mine["path"] == "/help" and mine["status"] == 200 and mine["ms"] >= 0


# ---------------------------------------------------------------- alerts
def rule(name):
    return next(r for r in RULES if r.name == name)


@req("FR-21")
def test_alert_opens_once_and_closes_by_itself(app, db, monkeypatch):
    message = ["Something is wrong."]
    told = []
    dog = Watchdog(app.state, rules=(Rule("test", "critical", lambda state: message[0]),))
    monkeypatch.setattr(dog, "_tell", lambda r, m: told.append(m))
    for _ in range(3):
        dog.run_once()
    assert one(db, "SELECT COUNT(*) FROM alert_event WHERE closed_at IS NULL") == 1
    message[0] = None
    dog.run_once()
    dog.run_once()
    assert told == ["Something is wrong.", None]
    assert one(db, "SELECT COUNT(*) FROM alert_event WHERE closed_at IS NULL") == 0


@req("FR-21", "NFR-08")
def test_waiting_for_the_models_is_not_an_error(app):
    """A release asks /readyz twice in a second and hears "503, not yet" until the models are loaded."""
    metrics = app.state.metrics
    for _ in range(30):
        metrics.observe("ready", 503, 0.01)
    assert rule("errors").check(app.state) is None and metrics.recent(5) == []
    assert 'route="ready",status="503"} 30' in metrics.prometheus()                 # still counted for /metrics


@req("FR-21")
def test_rules(app, db, monkeypatch, service):
    state, t = app.state, [0.0]
    state.metrics = Metrics(clock=lambda: t[0])
    assert [r.name for r in RULES if r.check(state)] == []
    for _ in range(5):
        state.metrics.observe("photo search", 303, 14.0)
    assert "95% take up to 14 s" in rule("slow searches").check(state)
    for _ in range(3):
        state.metrics.observe("home", 500, 0.1)
    assert "3 of the last 8 requests failed" in rule("errors").check(state)
    for _ in range(50):
        service.by_text("banana")
    assert "100% of the last 50 searches" in rule("many no match").check(state)
    t[0] = 1000.0
    assert rule("errors").check(state) is None                                  # old errors are forgotten
    state.settings = replace(state.settings, fake_models=False, backup_hours=24)
    assert "photo, label, text" in rule("models not loaded").check(state)
    assert "no fresh backup" in rule("old backup").check(state)
    monkeypatch.setattr(monitoring.shutil, "disk_usage", lambda p: type("D", (), {"free": 4e8}))
    assert "Only 0.4 GB" in rule("disk almost full").check(state)


@req("FR-21")
def test_alert_is_sent_to_a_webhook(app, monkeypatch):
    sent = []

    class Answer:
        def close(self):
            pass

    def urlopen(request, timeout):
        sent.append((request.full_url, json.loads(request.data)))
        if len(sent) > 1:
            raise OSError("no internet")
        return Answer()
    monkeypatch.setattr(monitoring.urllib.request, "urlopen", urlopen)
    app.state.settings = replace(app.state.settings, alert_webhook_url="https://hooks.example/abc")
    dog = Watchdog(app.state)
    dog._tell(rule("errors"), "3 of the last 8 requests failed.")
    dog._tell(rule("errors"), None)                                             # no internet: must not crash
    assert sent == [("https://hooks.example/abc", {"rule": "errors", "level": "critical", "text": "3 of the last 8 requests failed."}),
                    ("https://hooks.example/abc", {"rule": "errors", "level": "solved", "text": "Solved: errors."})]


@req("FR-22", "FR-21")
def test_automatic_backup(app, db):
    app.state.settings = replace(app.state.settings, backup_hours=24)
    dog = Watchdog(app.state)
    dog.run_once()
    dog.run_once()                                                              # the second time it is still fresh
    assert len(list_backups(app.state.settings.backup_dir)) == 1
    assert monitoring.backup_age_hours(app.state.settings.backup_dir) < 0.1


@req("FR-21")
def test_watchdog_survives_its_own_errors(app, monkeypatch):
    calls = []

    def broken():
        calls.append(1)
        raise OSError("disk")
    dog = Watchdog(app.state, seconds=0.01)
    monkeypatch.setattr(dog, "run_once", broken)
    dog.start()
    while len(calls) < 3:
        pass
    dog.stop()
    assert not dog._thread.is_alive()


def test_percentile():
    assert percentile([], 0.95) == 0 and percentile([3, 1, 2], 0.5) == 2 and percentile(range(100), 0.95) == 95


# ---------------------------------------------------------------- environments
@req("NFR-11")
def test_environments_never_share_anything():
    all_settings = [load_settings(env, environ={}) for env in ENVIRONMENTS]
    assert len({s.port for s in all_settings}) == len({s.db_path for s in all_settings}) == 3
    assert len({s.backup_dir for s in all_settings}) == len({s.photo_dir for s in all_settings}) == 3
    prod, uat = all_settings[2], all_settings[1]
    assert replace(uat, env="prod", port=prod.port) == prod                     # UAT tests what PROD runs
    assert not prod.debug and not prod.fake_models and prod.backup_hours == 24


@req("NFR-11")
def test_settings_from_the_system_win(monkeypatch):
    s = load_settings(environ={"CPF_ENV": "uat", "CPF_PORT": "9000", "CPF_SECURE_COOKIES": "true", "CPF_CLIP_TAG": "original"})
    assert (s.env, s.port, s.secure_cookies, s.clip_tag) == ("uat", 9000, True, "original")
    with pytest.raises(ValueError, match="unknown environment"):
        load_settings("test")


@req("NFR-11")
def test_ribbon_shows_which_system_it_is(settings, db):
    for env, words in (("dev", "Developer system"), ("uat", "Test system"), ("prod", None)):
        app = create_app(settings)
        app.state.settings = replace(settings, env=env)
        with TestClient(app) as c:
            text = c.get("/help").text
            assert (words in text) if words else ("ribbon" not in text)


# ---------------------------------------------------------------- command line
@pytest.fixture
def shell(settings, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(manage, "load_settings", lambda env: replace(settings, env=env))
        manage.main(list(args))
        return capsys.readouterr().out
    return run


@req("FR-15", "FR-22", "NFR-11")
def test_setup_check_backup_restore(shell, settings, tmp_path):
    file = tmp_path / "shop.csv"
    file.write_text("part_number,category,name\nAAA-0001,BATTERY,Battery one\nBBB-0002,RIM,Rim\nX,RIM,bad\n", encoding="utf-8")
    out = shell("setup", "--env", "uat", "--file", str(file))
    assert "2 new parts, 0 updated, 1 bad rows" in out and "too short" in out
    base = Database(tmp_path / "uat" / "parts.db")
    assert one(base, "SELECT COUNT(*) FROM part_type") == 50 and one(base, "SELECT COUNT(*) FROM part_type_name") > 200
    assert one(base, "SELECT display_name FROM part_type WHERE code = 'CARBERATOR'") == "Carburetor"
    shell("backup", "--env", "uat")
    with base.writing() as conn:
        conn.execute("DELETE FROM part")
    assert "restored parts_" in shell("restore", "--env", "uat") and "'part': 2" in shell("check", "--env", "uat")
    with pytest.raises(SystemExit):
        shell("restore", "--env", "prod")                                       # no backup there
    with pytest.raises(SystemExit):
        shell("check", "--env", "prod")


@req("FR-01", "NFR-11")
def test_setup_and_upgrade_bring_the_photo_vectors(shell, settings, tmp_path, monkeypatch):
    import numpy as np
    vectors = tmp_path / "catalogue_photos.npz"
    monkeypatch.setattr("car_part_retrieval.config.catalogue_photo_file", lambda tag: vectors)
    file = tmp_path / "shop.csv"
    file.write_text("part_number,category,name,product_id\nAAA-0001,BATTERY,Battery one,B000000001\n"
                    "BBB-0002,RIM,Rim,B000000002\nCCC-0003,RIM,Rim two,\n", encoding="utf-8")
    assert "0 photo vectors" in shell("setup", "--env", "uat", "--file", str(file))
    np.savez(vectors, product_id=np.array(["B000000002", "B000000009"]), vectors=np.eye(2, 4, dtype="float32"))
    assert "photo vectors added: 1" in shell("migrate", "--env", "uat")          # an old database gets them too
    base = Database(tmp_path / "uat" / "parts.db")
    assert rows(base, "SELECT part_number FROM part JOIN part_photo_vector USING (part_id)") == [{"part_number": "BBB-0002"}]
    assert "photo vectors added: 0" in shell("migrate", "--env", "uat")


@req("NFR-01")
def test_the_first_customer_does_not_wait_for_the_indexes(app, caplog):
    from backend.app import _warm_up
    with caplog.at_level(logging.INFO):
        _warm_up(app.state)
    assert "models ready" in caplog.text and "could not be loaded" not in caplog.text
    version = app.state.catalogue.snapshot().version
    assert app.state.catalogue._texts[0] == app.state.catalogue._photos[0] == version


@req("FR-15", "NFR-11")
def test_setup_on_a_computer_with_no_catalogue_at_all(shell, tmp_path, monkeypatch):
    monkeypatch.setattr("car_part_retrieval.config.CATALOGUE", tmp_path / "empty")
    with pytest.raises(SystemExit, match="No catalogue found"):
        shell("setup", "--env", "uat")
    file = tmp_path / "shop.csv"
    file.write_text("part_number,category,name\nAAA-0001,BATTERY,Battery one\n", encoding="utf-8")
    assert "1 new parts" in shell("setup", "--env", "uat", "--file", str(file))


@req("FR-18", "FR-13")
def test_first_admin_from_the_command_line(shell, settings, db):
    out = shell("add-user", "--env", "dev", "--name", "chenda", "--role", "admin")
    password = re.search(r"password (\S+)", out).group(1)
    with TestClient(create_app(settings)) as c:
        assert c.post("/login", data={"username": "chenda", "password": password}).status_code == 200
        assert c.get("/admin/system").status_code == 200
    assert "user chenda" in shell("add-user", "--name", "chenda")                # the same again = a new password
    assert password not in str(rows(db, "SELECT * FROM app_user"))
    with pytest.raises(SystemExit):
        shell("add-user")


@req("NFR-11")
def test_run_and_stop(shell, settings, monkeypatch):
    """`run` starts the server; the stop file of `stop` ends it politely."""
    import time

    import uvicorn
    seen = {}

    def fake_run(server):
        seen.update(title=server.config.app.title, port=server.config.port)
        shell("stop")
        end = time.time() + 10
        while not server.should_exit and time.time() < end:
            time.sleep(0.05)
        seen["stopped"] = server.should_exit
    settings.folder.mkdir(parents=True)
    monkeypatch.setattr(uvicorn.Server, "run", fake_run)
    shell("run")
    assert seen == {"title": "Car Part Finder", "port": 8001, "stopped": True}
    assert not (settings.folder / "stop.request").exists()


# ---------------------------------------------------------------- models
@req("NFR-08")
def test_each_model_is_loaded_once_even_with_many_visitors():
    import threading
    made = []
    engines = Engines({"photo": lambda: made.append(1) or object()})
    threads = [threading.Thread(target=lambda: engines.photo) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 1 and engines.ready() == {"photo": True}


@req("NFR-02")
def test_vectors_of_another_text_model_are_never_used(service, db):
    """After a change of the text model the old vectors must be computed again, not compared."""
    service.by_text("something")
    with db.writing() as conn:
        conn.execute("UPDATE part_vector SET model = 'old model', vector = zeroblob(8)")
    service.catalogue._texts = (None, None)                                     # as after a new start
    assert service.by_text("Brake Pad Ceramic Front Brake Pad Set TRQ").type_code == "BRAKE PAD"
    assert rows(db, "SELECT DISTINCT model FROM part_vector") == [{"model": "stand-in text model"}]


@req("FR-14", "NFR-01")
def test_only_changed_parts_are_computed_again(service, db):
    from backend.repositories import Parts
    service.by_text("something")
    seen, embed = [], service.engines.text.embed
    service.engines.text.embed = lambda texts: seen.append(len(texts)) or embed(texts)
    with db.writing() as conn:
        Parts(conn).add({"part_number": "RIM-0001", "type_code": "RIM", "name": "Alloy rim"})
    service.by_text("Alloy rim wheel")
    assert seen == [1, 1]                                                       # one new part, one question


@req("NFR-08", "FR-01")
def test_many_customers_at_the_same_time(client, db):
    from concurrent.futures import ThreadPoolExecutor
    photo = png("BATTERY", 0.95)

    def ask(i):
        if i % 2:
            return client.get("/search/text?q=PH4967").status_code
        return client.post("/search/photo", files={"photo": ("a.png", photo, "image/png")}).status_code
    with ThreadPoolExecutor(12) as pool:
        assert set(pool.map(ask, range(60))) == {200}
    assert one(db, "SELECT COUNT(*) FROM search") == 60
    assert client.post("/login", data={"username": "dara", "password": PASSWORD}).status_code == 200
