"""A small shop for the web app tests: stand-in AI models, 14 parts, one admin and one staff account."""
import io
import re
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import security
from backend.app import create_app
from backend.catalogue_files import check_file, import_rows
from backend.database import Database
from backend.engines import build_engines
from backend.fake_engines import test_photo
from backend.manage import part_types
from backend.repositories import Users
from backend.settings import Settings

PASSWORD = "Angkor-7-Temple"
CATALOGUE = (Path(__file__).parents[1] / "small_shop.csv").read_text(encoding="utf-8")


def png(type_code="BATTERY", score=0.95, label=(), **kw):
    """The bytes of a photo that the stand-in models understand."""
    out = io.BytesIO()
    test_photo(type_code, score, label, **kw).save(out, "PNG")
    return out.getvalue()


@pytest.fixture(scope="session")
def ready_database(tmp_path_factory):
    """Made once per run, copied for each test."""
    file = tmp_path_factory.mktemp("shop") / "parts.db"
    db = Database(file)
    db.migrate()
    with db.writing() as conn:
        part_types(conn)
        checked = check_file(conn, CATALOGUE.encode())
        assert not checked.problems, checked.problems
        import_rows(conn, checked.rows)
        hashed = security.hash_password(PASSWORD)
        Users(conn).add("sokha", hashed, "admin")
        Users(conn).add("dara", hashed, "staff")
    db.backup(file.parent / "copy", stamp="20260101_000000")
    return next((file.parent / "copy").glob("*.db"))


@pytest.fixture
def settings(tmp_path):
    return Settings(env="dev", var_dir=tmp_path, fake_models=True, backup_hours=0, photo_searches_per_minute=500,
                    text_searches_per_minute=500, logins_per_minute=500)


@pytest.fixture
def db(settings, ready_database):
    settings.folder.mkdir(parents=True)
    shutil.copyfile(ready_database, settings.db_path)
    base = Database(settings.db_path)
    base.migrate()
    return base


@pytest.fixture
def app(settings, db):
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app, follow_redirects=True) as c:
        yield c


@pytest.fixture
def service(db, settings):
    """The search without the web pages around it."""
    from backend.catalogue_index import CatalogueIndex
    from backend.search_service import SearchService
    engines = build_engines(settings)
    return SearchService(db, engines, CatalogueIndex(db, engines))


class SignedIn:
    """A browser session of the staff: post() adds the secret token of our forms."""

    def __init__(self, client, name):
        self.client = client
        page = client.post("/login", data={"username": name, "password": PASSWORD})
        assert page.status_code == 200, page.text
        self.csrf = re.search(r'name="csrf" value="([^"]+)"', page.text).group(1)

    def get(self, url, **kw):
        return self.client.get(url, **kw)

    def post(self, url, data=None, **kw):
        return self.client.post(url, data={"csrf": self.csrf} | (data or {}), **kw)


@pytest.fixture
def staff(client):
    return SignedIn(client, "dara")


@pytest.fixture
def admin(client):
    return SignedIn(client, "sokha")


def rows(db, sql, *args):
    with db.reading() as conn:
        return [dict(r) for r in conn.execute(sql, args)]


def one(db, sql, *args):
    with db.reading() as conn:
        r = conn.execute(sql, args).fetchone()
        return r[0] if r else None
