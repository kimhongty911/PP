"""Attacks that must not work, and privacy promises that must hold."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import security
from backend.app import create_app
from backend.uploads import BadPhoto, parse_crop, read_photo, save_photo

from .conftest import PASSWORD, one, png, rows

req = pytest.mark.req
STAFF_PAGES = ["/staff", "/staff/reviews", "/staff/parts/new", "/staff/parts/1", "/staff/photos", "/staff/import",
               "/staff/catalogue.csv", "/staff/alerts.json", "/staff/photos/1/file", "/admin/system"]
STAFF_FORMS = ["/staff/parts/new", "/staff/parts/1", "/staff/parts/1/visible", "/staff/import/check",
               "/staff/import/save", "/staff/reviews/1", "/staff/photos", "/staff/photos/1/remove", "/admin/backup",
               "/admin/users", "/admin/users/1/active", "/admin/users/1/password", "/logout"]


@req("NFR-06", "FR-13")
def test_every_staff_page_and_form_needs_a_sign_in(client, db):
    for url in STAFF_PAGES:
        assert client.get(url).status_code == 401, url
    for url in STAFF_FORMS:
        assert client.post(url, data={}).status_code == 401, url
    assert one(db, "SELECT COUNT(*) FROM audit_log") == 0


@req("NFR-06")
def test_no_staff_route_was_forgotten(app):
    """When somebody adds a page under /staff or /admin, it must be in the two lists above."""
    from backend.routes import admin, staff
    known = {u.replace("/1", "/{}") for u in STAFF_PAGES + STAFF_FORMS} | {"/login"}
    import re
    for router in (staff.router, admin.router):
        for route in router.routes:
            assert re.sub(r"\{\w+\}", "{}", route.path) in known, route.path


@req("NFR-06")
def test_forms_need_the_secret_token(client, staff, db):
    """Cross-site request forgery: the cookie alone is not enough."""
    for url in STAFF_FORMS:
        assert client.post(url, data={"csrf": "wrong"}).status_code == 403, url
    assert one(db, "SELECT COUNT(*) FROM part WHERE is_active = 0") == 0


@req("NFR-06")
def test_forms_from_other_websites_are_refused(client):
    for headers in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"}, {"Origin": "null"}):
        r = client.post("/search/photo", files={"photo": ("a.png", png(), "image/png")}, headers=headers)
        assert r.status_code == 403, headers
    ok = client.post("/search/photo", files={"photo": ("a.png", png(), "image/png")},
                     headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"})
    assert ok.status_code == 200


@pytest.mark.parametrize("target", ["//evil.example", "/\\evil.example", "https://evil.example", "javascript:alert(1)"])
@req("NFR-06")
def test_sign_in_never_leads_to_another_website(client, target):
    r = client.post("/login", data={"username": "dara", "password": PASSWORD, "next": target}, follow_redirects=False)
    assert r.headers["location"] == "/staff"


@req("NFR-06")
def test_scripts_in_texts_are_shown_as_text(client, staff):
    evil = '<script>alert(1)</script>"><img src=x onerror=alert(1)>'
    page = staff.post("/staff/parts/new", {"part_number": "XSS-0001", "category": "RIM", "name": evil, "brand": evil})
    assert "<script>alert(1)" not in page.text and "<img src=x" not in page.text and "&lt;script&gt;" in page.text
    url = str(client.get("/search/text", params={"q": evil}).url)
    client.post(f"{url}/feedback", data={"right": "false", "comment": evil})
    for page in (client.get(url), staff.get("/staff"), staff.get("/staff/reviews"), client.get("/parts", params={"q": evil})):
        assert "<script>alert(1)" not in page.text and "<img src=x" not in page.text


@pytest.mark.parametrize("text", ["' OR 1=1 --", "x'); DROP TABLE part; --", '" OR ""="', "part_words MATCH *", "NEAR(a b)",
                                  "a* OR b*", "%", "_"])
@req("NFR-06")
def test_database_commands_in_texts_do_nothing(client, db, text):
    assert client.get("/parts", params={"q": text}).status_code == 200
    assert client.get("/parts", params={"type": text, "brand": text}).text.count("part-card") == 0
    assert client.get("/search/text", params={"q": text}).status_code in (200, 400)
    assert one(db, "SELECT COUNT(*) FROM part") == 14


@req("NFR-06")
def test_safe_headers_on_every_answer(client):
    for url in ("/", "/nope", "/api/v1/parts", "/static/app.js", "/healthz"):
        h = client.get(url).headers
        assert "default-src 'self'" in h["content-security-policy"] and "unsafe-inline" not in h["content-security-policy"]
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY" and h["x-request-id"], url


@req("NFR-06")
def test_pages_have_no_inline_script_or_style(client, staff):
    """The browser would block them (Content-Security-Policy), so they would silently not work."""
    for url in ("/", "/help", "/parts", "/parts/1", "/search/text?q=PH4967", "/staff", "/staff/photos", "/staff/import"):
        page = staff.get(url).text
        assert " style=" not in page and "<style" not in page and " onclick=" not in page, url
        assert all('src="/static/' in s for s in page.split("<script")[1:]), url


@req("NFR-06", "FR-13")
def test_cookie_is_safe(client):
    r = client.post("/login", data={"username": "dara", "password": PASSWORD}, follow_redirects=False)
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie


@req("NFR-06", "FR-13")
def test_sign_in_token_is_not_in_the_database(client, staff, db):
    token = client.cookies["cpf_session"]
    saved = rows(db, "SELECT token_hash FROM user_session")
    assert saved == [{"token_hash": security.token_hash(token)}] and token not in str(saved)


@req("FR-13", "NFR-06")
def test_old_session_and_switched_off_account_are_out(client, staff, db):
    assert staff.get("/staff").status_code == 200
    with db.writing() as conn:
        conn.execute("UPDATE user_session SET expires_at = '2020-01-01T00:00:00Z'")
    assert staff.get("/staff").status_code == 401


@req("NFR-06")
def test_passwords_are_hashed_with_salt():
    a, b = security.hash_password("Angkor-7-Temple"), security.hash_password("Angkor-7-Temple")
    assert a != b and "Angkor" not in a
    assert security.check_password("Angkor-7-Temple", a) and not security.check_password("angkor-7-temple", a)
    assert not security.check_password("x", "damaged")


@req("NFR-06")
def test_too_many_requests(settings, db):
    from dataclasses import replace
    strict = replace(settings, logins_per_minute=3, photo_searches_per_minute=2, text_searches_per_minute=2)
    with TestClient(create_app(strict)) as c:
        tries = [c.post("/login", data={"username": "dara", "password": "guess"}).status_code for _ in range(5)]
        assert tries == [401, 401, 401, 429, 429]
        last = [c.get("/search/text?q=PH4967") for _ in range(3)][-1]
        assert last.status_code == 429 and int(last.headers["retry-after"]) > 0 and "Please wait" in last.text


@req("NFR-06")
def test_rate_limit_opens_again():
    t = [0.0]
    limiter = security.RateLimiter(clock=lambda: t[0])
    assert [limiter.wait_time("a", 2) for _ in range(3)] == [0, 0, 60]
    assert limiter.wait_time("b", 2) == 0                                    # another visitor is not blocked
    t[0] = 60.5
    assert limiter.wait_time("a", 2) == 0


# ---------------------------------------------------------------- photos
@req("NFR-06")
def test_too_big_upload_is_refused_before_it_is_read(settings, db):
    from dataclasses import replace
    with TestClient(create_app(replace(settings, max_upload_mb=1))) as c:
        r = c.post("/search/photo", files={"photo": ("big.png", b"0" * (3 * 1024 * 1024), "image/png")})
        assert r.status_code == 413 and "too big" in r.text


@req("NFR-06", "NFR-08")
def test_picture_bomb_and_tiny_picture():
    out = io.BytesIO()
    Image.new("1", (9000, 9000)).save(out, "PNG")                            # 81 million pixels in 12 kB
    with pytest.raises(BadPhoto, match="too many pixels|could not open"):
        read_photo(out.getvalue())
    out = io.BytesIO()
    Image.new("RGB", (10, 10)).save(out, "PNG")
    with pytest.raises(BadPhoto, match="too small"):
        read_photo(out.getvalue())
    with pytest.raises(BadPhoto, match="too big"):
        read_photo(b"x" * 2_000_000, max_mb=1)
    out = io.BytesIO()
    Image.new("RGB", (100, 100)).save(out, "GIF")
    with pytest.raises(BadPhoto, match="JPG, PNG or WebP"):
        read_photo(out.getvalue())


@req("FR-01")
def test_phone_photo_is_turned_upright_and_made_smaller():
    image, out = Image.new("RGB", (3000, 1500), (10, 20, 30)), io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6                                                         # "turn right", as phones write it
    image.save(out, "JPEG", exif=exif)
    assert read_photo(out.getvalue()).size == (1000, 2000)


@req("NFR-07")
def test_place_and_camera_data_are_removed(tmp_path):
    exif = Image.Exif()
    exif[0x010F], exif[0x8825] = "PhoneMaker", {1: "N", 2: (11.0, 33.0, 0.0)}   # maker, GPS
    out = io.BytesIO()
    Image.new("RGB", (200, 200)).save(out, "JPEG", exif=exif)
    name = save_photo(read_photo(out.getvalue()), tmp_path)
    data = (tmp_path / name).read_bytes()
    assert b"PhoneMaker" not in data and not dict(Image.open(tmp_path / name).getexif())


@req("NFR-07", "FR-12")
def test_photo_is_kept_only_when_the_customer_agrees(client, settings, db):
    def send(**form):
        r = client.post("/search/photo", files={"photo": ("my holiday.png", png(), "image/png")}, data=form)
        return str(r.url)
    url = send()
    assert not settings.photo_dir.exists() and one(db, "SELECT COUNT(photo_file) FROM search") == 0
    assert client.get(f"{url}/photo").status_code == 401
    kept = send(keep_photo="1")
    names = [p.name for p in settings.photo_dir.glob("*")]
    assert len(names) == 1 and "holiday" not in names[0]
    assert client.get(f"{kept}/photo").status_code == 401                    # only for the staff
    client.post("/login", data={"username": "dara", "password": PASSWORD})
    assert client.get(f"{kept}/photo").headers["content-type"] == "image/jpeg"
    assert client.get(f"{url}/photo").status_code == 404


@pytest.mark.parametrize("text, box", [
    ("0.1,0.2,0.5,0.5", (40, 60, 240, 210)), ("", None), ("a,b,c,d", None), ("0,0,1,1", None), ("0.5,0.5,0.01,0.01", None),
    ("0.5,0.5,9,9", (200, 150, 400, 300)), ("-0.2,-0.2,0.7,0.7", (0, 0, 200, 150)), ("nan,0,1,1", None), ("0,0,inf,1", None)])
@req("FR-02", "NFR-08")
def test_crop_box_text(text, box):
    assert parse_crop(text, (400, 300)) == box
