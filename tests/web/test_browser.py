"""The pages in a real Chrome: phone and desktop, finger, mouse and keyboard, accessibility, no internet.

Skipped when Google Chrome or Playwright is not installed. axe-core (tests/vendor) checks WCAG 2.2 AA.
"""
import io
import shutil
import socket
import threading
import time
from pathlib import Path

import pytest

from backend.app import create_app
from backend.database import Database
from backend.settings import Settings

from .conftest import PASSWORD, png

playwright = pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
pytestmark = pytest.mark.browser
req = pytest.mark.req
AXE = (Path(__file__).parents[1] / "vendor" / "axe.min.js").read_text(encoding="utf-8")
SIZES = {"small phone": (320, 640), "phone": (390, 844), "tablet": (820, 1180), "desktop": (1280, 860)}
CUSTOMER = ["/", "/parts", "/parts?type=BRAKE+PAD", "/parts/1", "/help", "/login", "/nope", "/search/text?q=PH4967",
            "/search/text?q=90915-YZZD3", "/search/text?q=car+battery", "/search/text?q=PH4968", "/search/text?q=banana"]
STAFF = ["/staff", "/staff/reviews", "/staff/parts/new", "/staff/parts/1", "/staff/photos", "/staff/import", "/admin/system"]


@pytest.fixture(scope="module")
def server(tmp_path_factory, ready_database):
    import uvicorn
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    settings = Settings(env="dev", var_dir=tmp_path_factory.mktemp("var"), port=port, fake_models=True, backup_hours=0,
                        photo_searches_per_minute=500, text_searches_per_minute=500, logins_per_minute=500)
    settings.folder.mkdir()
    shutil.copyfile(ready_database, settings.db_path)
    Database(settings.db_path).migrate()
    app = create_app(settings)
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=web.run, daemon=True)
    thread.start()
    while not web.started:
        time.sleep(0.05)
    yield type("Server", (), {"url": f"http://127.0.0.1:{port}", "app": app})
    web.should_exit = True
    thread.join(10)


@pytest.fixture(scope="module")
def chrome():
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", args=["--disable-gpu"])
        except playwright.Error as e:
            pytest.skip(f"Google Chrome is not installed: {str(e)[:80]}")
        yield browser
        browser.close()


@pytest.fixture
def open_page(chrome, server):
    """open_page("phone") -> a new visitor. At the end: no script error, and nothing came from the internet."""
    contexts, problems = [], []

    def new(size="desktop", **kw):
        width, height = SIZES[size]
        context = chrome.new_context(viewport={"width": width, "height": height}, base_url=server.url,
                                     has_touch=size != "desktop", **kw)
        contexts.append(context)
        page = context.new_page()
        page.set_default_timeout(10_000)
        page.on("pageerror", lambda e: problems.append(f"script error: {e}"))
        page.on("console", lambda m: problems.append(m.text) if m.type == "error" and "status of 4" not in m.text else None)
        page.on("request", lambda r: problems.append(f"internet: {r.url}")
                if not r.url.startswith((server.url, "data:", "blob:")) else None)
        return page
    yield new
    for c in contexts:
        c.close()
    assert not problems, problems


def sign_in(page):
    page.goto("/login")
    page.fill("#username", "sokha")
    page.fill("#password", PASSWORD)
    page.click("main button[type=submit]")
    page.wait_for_url("**/staff")


def choose_photo(page, data):
    page.set_input_files("#photo", {"name": "part.png", "mimeType": "image/png", "buffer": data})
    page.wait_for_selector("#cropper:not([hidden])")


def axe(page):
    page.evaluate(AXE + ";0")
    found = page.evaluate("axe.run(document, {rules: {'target-size': {enabled: true}}})")["violations"]
    return [f"{v['impact']} {v['id']}: {v['nodes'][0]['html'][:120]}" for v in found]


# ---------------------------------------------------------------- every page
@pytest.mark.parametrize("who", ["customer", "staff"])
@pytest.mark.parametrize("size", ["phone", "desktop"])
@req("NFR-05")
def test_no_accessibility_problems(open_page, size, who):
    page = open_page(size)
    if who == "staff":
        sign_in(page)
    problems = {}
    for url in STAFF if who == "staff" else CUSTOMER:
        page.goto(url)
        if found := axe(page):
            problems[url] = found
    assert not problems


@pytest.mark.parametrize("size", list(SIZES))
@req("NFR-04", "NFR-10")                       # open_page also fails when a page asks the internet for anything
def test_no_page_scrolls_sideways(open_page, size):
    page = open_page(size)
    sign_in(page)
    wide = {}
    for url in CUSTOMER + STAFF:
        page.goto(url)
        over = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        if over > 0:
            wide[url] = over
    assert not wide


# ---------------------------------------------------------------- photo search
@req("FR-01", "FR-03", "FR-08", "NFR-04")
def test_photo_search_on_a_phone(open_page):
    page = open_page("phone")
    page.goto("/")
    choose_photo(page, png("OIL FILTER", 0.93, ["FRAM", "PH4967"], size=(900, 700)))
    page.tap("#photo-form button[type=submit]")
    page.wait_for_url("**/search/*")
    assert page.inner_text("h1") == "PH4967"
    assert page.is_visible("#my-photo")                          # my own photo, although the shop did not keep it
    assert page.inner_text(".read >> nth=1") == "PH4967"
    assert not axe(page)


@req("FR-02", "NFR-05")
def test_box_with_mouse_and_with_keys_only(open_page):
    page = open_page()
    page.goto("/")
    choose_photo(page, png("SPARK PLUG", 0.9, size=(800, 600)))
    r = page.locator("#stage").bounding_box()
    page.mouse.move(r["x"] + 0.1 * r["width"], r["y"] + 0.2 * r["height"])
    page.mouse.down()
    page.mouse.move(r["x"] + 0.5 * r["width"], r["y"] + 0.7 * r["height"], steps=4)
    page.mouse.up()
    assert [round(float(v), 1) for v in page.input_value("#crop").split(",")] == [0.1, 0.2, 0.4, 0.5]
    page.click("#crop-clear")
    assert page.input_value("#crop") == ""
    page.focus("#crop-add")
    page.keyboard.press("Enter")                                 # a box in the middle, already selected
    for key in ("ArrowLeft", "ArrowUp", "Shift+ArrowRight", "Shift+ArrowDown"):
        page.keyboard.press(key)
    assert page.input_value("#crop") == "0.1800,0.1800,0.6200,0.6200"
    assert not axe(page)
    page.click("#photo-form button[type=submit]")                # the box leaves out the corner with the mark
    page.wait_for_url("**/search/*")
    assert "not sure" in page.inner_text("h1")


@req("FR-02", "FR-08")
def test_the_answer_page_shows_the_part_that_yolo_found(open_page):
    from .test_customer import street_photo
    out = io.BytesIO()
    street_photo().save(out, "PNG")
    page = open_page("phone")
    page.goto("/")
    choose_photo(page, out.getvalue())
    page.tap("#photo-form button[type=submit]")
    page.wait_for_url("**/search/*")
    assert page.inner_text("h1") == "Spark plug" and "We found this in your photo" in page.inner_text("#found")
    mine, box = page.locator("#my-photo img").bounding_box(), page.locator(".found-box").bounding_box()
    place = [(box["x"] - mine["x"]) / mine["width"], (box["y"] - mine["y"]) / mine["height"], box["width"] / mine["width"]]
    assert [round(v, 2) for v in place] == pytest.approx([0.125, 0.083, 0.25], abs=0.02)
    assert not axe(page)


@req("FR-02")
def test_box_with_a_finger(open_page):
    page = open_page("phone")
    page.goto("/")
    choose_photo(page, png(size=(800, 600)))
    page.tap("#crop-add")
    r = page.locator("#stage").bounding_box()
    touch = page.context.new_cdp_session(page)

    def finger(kind, *at):
        points = [{"x": r["x"] + at[0] * r["width"], "y": r["y"] + at[1] * r["height"]}] if at else []
        touch.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})
    finger("touchStart", 0.5, 0.5)
    finger("touchMove", 0.4, 0.45)
    finger("touchMove", 0.3, 0.4)
    finger("touchEnd")
    assert [round(float(v), 1) for v in page.input_value("#crop").split(",")] == [0.0, 0.1, 0.6, 0.6]


@req("FR-01", "NFR-08")
def test_wrong_file_is_explained_before_sending(open_page):
    page = open_page("phone")
    page.goto("/")
    page.set_input_files("#photo", {"name": "a.pdf", "mimeType": "application/pdf", "buffer": b"%PDF"})
    assert "JPG, PNG or WebP" in page.inner_text("#photo-problem")
    page.set_input_files("#photo", {"name": "big.jpg", "mimeType": "image/jpeg", "buffer": b"0" * (11 * 1024 * 1024)})
    assert "too big" in page.inner_text("#photo-problem")
    choose_photo(page, png())
    assert page.is_hidden("#photo-problem")


@req("NFR-04")
def test_back_button_gives_a_usable_form(open_page):
    page = open_page("phone")
    page.goto("/")
    page.fill("#q", "PH4967")
    page.press("#q", "Enter")
    page.wait_for_url("**/search/*")
    page.go_back()
    assert page.is_enabled("#text-form button")


@req("NFR-04", "NFR-08")
def test_works_without_javascript(open_page):
    page = open_page("phone", java_script_enabled=False)
    page.goto("/")
    page.set_input_files("#photo", {"name": "part.png", "mimeType": "image/png", "buffer": png("BATTERY", 0.95)})
    page.click("#photo-form button[type=submit]")
    page.wait_for_url("**/search/*")
    assert page.inner_text("h1") == "Battery"
    page.fill("#comment", "right")
    page.click("text=Yes, right")
    assert "Thank you" in page.inner_text(".thanks")


@req("NFR-05")
def test_keyboard_only_search(open_page):
    page = open_page()
    page.goto("/")
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.className") == "skip"
    page.keyboard.press("Enter")
    assert page.evaluate("document.activeElement.id") == "main"
    for _ in range(12):
        page.keyboard.press("Tab")
        if page.evaluate("document.activeElement.id") == "q":
            break
    page.keyboard.type("car battery")
    page.keyboard.press("Enter")
    page.wait_for_url("**/search/*")
    assert page.inner_text("h1") == "Battery"


# ---------------------------------------------------------------- staff
@req("FR-17", "NFR-05")
def test_charts_have_marks_tooltips_and_tables(open_page):
    page = open_page()
    sign_in(page)
    for q in ("PH4967", "banana", "car battery"):
        page.goto(f"/search/text?q={q}")
    page.goto("/staff")
    page.wait_for_selector("[data-chart=columns] svg .s1")
    assert page.locator("[data-chart=bars] .s1").count() >= 4
    last = page.locator("[data-chart=columns] .hit").last
    last.hover()
    assert "Found: " in page.inner_text("[data-chart=columns] .tooltip")
    page.click("[data-chart=columns] summary")
    assert page.locator("[data-chart=columns] tbody tr").count() == 14


@req("FR-21")
def test_new_alert_appears_without_loading_the_page_again(open_page, server):
    from backend.repositories import System
    page = open_page()
    page.clock.install()
    sign_in(page)
    db = server.app.state.db
    with db.writing() as conn:
        System(conn).open_alert("browser test", "critical", "The test alert.")
    page.clock.fast_forward(16_000)
    page.wait_for_selector("#alerts >> text=The test alert.")
    with db.writing() as conn:
        System(conn).close_alert("browser test")
    page.clock.fast_forward(16_000)
    page.wait_for_selector("#alerts >> text=The test alert.", state="detached")


@req("FR-16", "NFR-04")
def test_staff_adds_and_removes_a_photo_on_a_phone(open_page):
    page = open_page("phone")
    sign_in(page)
    page.goto("/staff/photos")
    page.select_option("#category", label="Radiator")
    page.set_input_files("#photos", {"name": "r.png", "mimeType": "image/png", "buffer": png("RADIATOR", 0.99)})
    page.click("text=Add the photos")
    assert "1 photo added" in page.inner_text(".alert.good")
    page.on("dialog", lambda d: d.accept())
    page.click("text=Remove")
    page.wait_for_load_state()
    assert page.locator(".photo-grid li").count() == 0
