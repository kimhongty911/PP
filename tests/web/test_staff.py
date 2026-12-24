"""What the shop staff does: sign in, parts, CSV files, review list, shop photos, dashboard, admin pages."""
import re

import pytest

from .conftest import PASSWORD, SignedIn, one, png, rows

req = pytest.mark.req
NEW = {"part_number": "MF-2040", "category": "OIL FILTER", "name": "Oil Filter MF", "brand": "Mann Filter",
       "fits": "Toyota Hilux 2015-2020", "price_usd": "5.50", "stock_quantity": "8", "description": ""}


# ---------------------------------------------------------------- sign in
@req("FR-13")
def test_sign_in_and_out(client, staff):
    assert "Dashboard" in staff.get("/staff").text
    staff.post("/logout")
    page = client.get("/staff")
    assert page.status_code == 401 and "Please sign in" in page.text


@pytest.mark.parametrize("name, password", [("dara", "wrong-password"), ("nobody", PASSWORD), ("", ""), ("dara", "")])
@req("FR-13", "NFR-06")
def test_wrong_sign_in_does_not_say_what_was_wrong(client, name, password):
    page = client.post("/login", data={"username": name, "password": password})
    assert page.status_code == 401 and "The user name or the password is not right" in page.text


@req("FR-13")
def test_after_sign_in_back_to_the_page_you_wanted(client):
    page = client.post("/login", data={"username": "dara", "password": PASSWORD, "next": "/staff/reviews"})
    assert page.url.path == "/staff/reviews"
    assert client.get("/login").url.path == "/staff"                         # already signed in


@req("FR-13", "FR-18")
def test_staff_cannot_open_the_admin_pages(staff):
    assert staff.get("/admin/system").status_code == 403
    assert staff.post("/admin/backup").status_code == 403
    assert "/admin/system" not in staff.get("/staff").text


# ---------------------------------------------------------------- parts
@req("FR-14", "FR-19")
def test_add_a_part_and_find_it_at_once(client, staff, db):
    page = staff.post("/staff/parts/new", NEW)
    assert page.url.path.startswith("/parts/") and "MF-2040" in page.text and "Toyota Hilux, 2015 to 2020" in page.text
    assert "Exact part number" in client.get("/search/text?q=MF2040").text   # no restart, no training
    assert one(db, "SELECT COUNT(*) FROM audit_log WHERE action = 'add' AND entity = 'part'") == 1


@req("FR-14")
def test_change_a_part(client, staff, db):
    number = one(db, "SELECT part_id FROM part WHERE part_number = 'PH4967'")
    form = staff.get(f"/staff/parts/{number}").text
    assert 'value="PH4967"' in form and "Toyota Corolla 2003-2008; Toyota Matrix 2003-2008" in form
    page = staff.post(f"/staff/parts/{number}", NEW | {"part_number": "PH4967", "price_usd": "4.99", "stock_quantity": "0"})
    assert "$4.99" in page.text and "Out of stock" in page.text
    assert rows(db, "SELECT COUNT(*) AS n FROM part_fitment WHERE part_id = ?", number) == [{"n": 1}]


@pytest.mark.parametrize("change, words", [
    ({"part_number": ""}, "Empty: part_number"), ({"part_number": "AB1"}, "too short"),
    ({"part_number": "ph-4967"}, "already a part"), ({"price_usd": "cheap"}, "Price is not a number"),
    ({"price_usd": "-3"}, "out of range"), ({"stock_quantity": "2.5"}, "Stock is not a number"),
    ({"category": "SPACESHIP"}, "Unknown part type")])
@req("FR-14")
def test_mistakes_in_the_form_are_explained_and_nothing_is_lost(staff, db, change, words):
    page = staff.post("/staff/parts/new", NEW | change)
    assert page.status_code == 400 and words in page.text.replace("&#39;", "'")
    assert "Oil Filter MF" in page.text                                      # what was typed is still there
    assert one(db, "SELECT COUNT(*) FROM part") == 14


@req("FR-14")
def test_hidden_part_is_gone_for_customers_only(client, staff, db):
    number = one(db, "SELECT part_id FROM part WHERE part_number = 'PH4967'")
    staff.post(f"/staff/parts/{number}/visible", {"visible": "false"})
    assert "PH4967" not in client.get("/parts?type=OIL FILTER").text
    assert "PH4967" in staff.get("/parts?type=OIL FILTER&hidden=true").text
    assert "No match" in client.get("/search/text?q=PH4967").text
    staff.post("/logout")
    assert client.get(f"/parts/{number}").status_code == 404
    again = SignedIn(client, "dara")
    again.post(f"/staff/parts/{number}/visible", {"visible": "true"})
    assert "Exact part number" in client.get("/search/text?q=PH4967").text


@req("FR-14")
def test_part_that_does_not_exist(staff):
    assert staff.get("/staff/parts/999").status_code == 404
    assert staff.post("/staff/parts/999", NEW).status_code == 404
    assert staff.post("/staff/parts/999/visible", {"visible": "true"}).status_code == 404


# ---------------------------------------------------------------- CSV
@req("FR-15")
def test_csv_is_checked_first_and_saved_after(client, staff, db):
    text = ("part_number,category,name,price_usd\nPH4967,OIL FILTER,New name,5.00\nNEW-0001,rim,Alloy rim,80\n"
            "NEW-0002,ROCKET,Rocket,1\nNEW-0001,RIM,Again,2\n")
    page = staff.post("/staff/import/check", files={"file": ("shop.csv", text.encode(), "text/csv")})
    assert "Nothing is saved yet" in page.text and "Save 2 good lines" in page.text
    assert "unknown part type" in page.text and "already in line 3" in page.text
    assert one(db, "SELECT COUNT(*) FROM part") == 14
    ticket = re.search(r'name="ticket" value="([0-9a-f]+)"', page.text).group(1)
    assert "2 parts are saved" in staff.post("/staff/import/save", {"ticket": ticket}).text
    assert one(db, "SELECT COUNT(*) FROM part") == 15
    assert one(db, "SELECT name FROM part WHERE part_number = 'PH4967'") == "New name"
    again = staff.post("/staff/import/save", {"ticket": ticket})
    assert again.status_code == 400 and "check it again" in again.text       # the same file cannot be saved twice


@pytest.mark.parametrize("data, words", [
    (b"\xff\xfe\x00bad", "not UTF-8"), (b"number,kind\n1,2\n", "missing column"), (b"", "missing column")])
@req("FR-15")
def test_files_that_cannot_be_read(staff, data, words):
    page = staff.post("/staff/import/check", files={"file": ("x.csv", data, "text/csv")})
    assert page.status_code == 200 and words in page.text and "no good line" in page.text


@req("FR-15")
def test_export_can_be_imported_again(staff):
    r = staff.get("/staff/catalogue.csv")
    assert r.headers["content-type"].startswith("text/csv") and "attachment" in r.headers["content-disposition"]
    assert r.text.startswith("\ufeffpart_number,category,name")
    page = staff.post("/staff/import/check", files={"file": ("again.csv", r.content, "text/csv")}).text
    assert "Save 14 good lines" in page


# ---------------------------------------------------------------- review list
@req("FR-12")
def test_review_list_is_closed_with_a_note(client, staff, db):
    url = str(client.get("/search/text?q=car battery").url)
    client.post(f"{url}/feedback", data={"right": "false", "comment": "I asked for a truck battery"})
    page = staff.get("/staff/reviews").text
    assert "I asked for a truck battery" in page and "Typed: car battery" in page
    number = one(db, "SELECT review_id FROM review_task")
    page = staff.post(f"/staff/reviews/{number}", {"note": "Added the truck battery"}).text
    assert "Nothing to check" in page
    assert "Added the truck battery" in staff.get("/staff/reviews?status=done").text


# ---------------------------------------------------------------- shop photos
def add(staff, *photos, category="RADIATOR"):
    return staff.post("/staff/photos", {"category": category},
                      files=[("photos", (f"{i}.png", data, "image/png")) for i, data in enumerate(photos)])


@req("FR-16")
def test_new_part_type_is_found_after_adding_photos_without_training(client, staff, settings):
    photo = png("RADIATOR", 0.97)
    before = client.post("/search/photo", files={"photo": ("a.png", photo, "image/png")}).text
    assert "No match" in before                                              # the model has no radiator photo yet
    assert "1 photo added" in add(staff, png("RADIATOR", 0.99)).text
    after = client.post("/search/photo", files={"photo": ("a.png", photo, "image/png")}).text
    assert "<h1 id=\"answer-title\">Radiator</h1>" in after
    assert len(list(settings.photo_dir.glob("*.jpg"))) == 1


@req("FR-16", "FR-07")
def test_a_shop_photo_counts_only_when_it_is_very_similar(client, staff):
    """Phone photos look alike (hands, floors, boxes): between the two limits only the study photos count."""
    add(staff, png("RADIATOR", 0.99))
    page = client.post("/search/photo", files={"photo": ("a.png", png("RADIATOR", 0.68), "image/png")}).text
    assert "No match" in page


@req("FR-16")
def test_remove_a_shop_photo(client, staff, db, settings):
    add(staff, png("RADIATOR", 0.99))
    number = one(db, "SELECT photo_id FROM gallery_photo")
    assert staff.get(f"/staff/photos/{number}/file").headers["content-type"] == "image/jpeg"
    staff.post(f"/staff/photos/{number}/remove")
    assert one(db, "SELECT COUNT(*) FROM gallery_photo") == 0 and not list(settings.photo_dir.glob("*.jpg"))
    assert "No match" in client.post("/search/photo", files={"photo": ("a.png", png("RADIATOR", 0.97), "image/png")}).text
    assert staff.get(f"/staff/photos/{number}/file").status_code == 404


@req("FR-16")
def test_same_photo_twice_and_a_broken_one(staff, db, settings):
    photo = png("RADIATOR", 0.99)
    page = add(staff, photo, photo, b"broken")
    assert "this photo was already added" in page.text and "could not open" in page.text
    assert one(db, "SELECT COUNT(*) FROM gallery_photo") == 1 and len(list(settings.photo_dir.glob("*.jpg"))) == 1
    assert add(staff, photo, category="NOTHING").status_code == 400


# ---------------------------------------------------------------- dashboard
@req("FR-17")
def test_evidence_has_words_for_every_rule(service):
    """No code words like "none" or "image, not sure" on the staff pages."""
    import re
    from pathlib import Path

    from backend.pages import EVIDENCE
    package = Path(__file__).parents[2] / "code" / "car_part_retrieval"
    rules = (package / "hybrid_decision.py").read_text(encoding="utf-8")
    texts = (package / "typed_search.py").read_text(encoding="utf-8")
    used = set(re.findall(r'Decision\("[A-Z ]+", [^,]+, "([^"]+)"', rules)) | set(re.findall(r'TextAnswer\("[A-Z ]+", "([^"]+)"', texts))
    assert len(used) == 9 and used == set(EVIDENCE)


@req("FR-17")
def test_dashboard_counts(client, staff):
    assert "No searches in the last 14 days" in staff.get("/staff").text
    for text in ("PH4967", "banana", "car battery", "car battery"):
        page = client.get("/search/text", params={"q": text})
    client.post(f"{page.url}/feedback", data={"right": "true"})
    board = staff.get("/staff").text
    assert re.search(r"<dt>Searches</dt><dd>4</dd>", board) and "<dd>75%</dd>" in board
    assert "1 of 1 answers" in board and board.count('<th scope="row">2') >= 14    # one row for each day
    assert staff.get("/staff?days=500").status_code == 400


# ---------------------------------------------------------------- admin
@req("FR-18", "FR-19")
def test_accounts(client, admin, db):
    page = admin.post("/admin/users", {"username": "bopha", "password": "Mekong-River-9", "role": "staff"})
    assert "The accounts are saved" in page.text and "bopha" in page.text
    number = one(db, "SELECT user_id FROM app_user WHERE username = 'bopha'")
    assert "sign in again" in admin.post(f"/admin/users/{number}/password", {"password": "Tonle-Sap-2026"}).text
    admin.post(f"/admin/users/{number}/active", {"active": "false"})
    admin.post("/logout")
    assert client.post("/login", data={"username": "bopha", "password": "Tonle-Sap-2026"}).status_code == 401
    assert {r["action"] for r in rows(db, "SELECT action FROM audit_log")} >= {"add", "new password", "switch off"}


@pytest.mark.parametrize("name, password, words", [
    ("dara", "Mekong-River-9", "already a user"), ("x", "Mekong-River-9", "3 to 40 letters"),
    ("sophea", "short", "at least 10"), ("sophea", "password123", "too easy"), ("sophea", "sophea-sophea-1", "must not contain")])
@req("FR-18", "NFR-06")
def test_bad_accounts(admin, name, password, words):
    page = admin.post("/admin/users", {"username": name, "password": password, "role": "staff"})
    assert page.status_code == 400 and words in page.text


@req("FR-18")
def test_the_last_admin_cannot_be_switched_off(admin, db):
    number = one(db, "SELECT user_id FROM app_user WHERE username = 'sokha'")
    page = admin.post(f"/admin/users/{number}/active", {"active": "false"})
    assert page.status_code == 400 and "last admin" in page.text
    assert admin.post(f"/admin/users/{number}/password", {"password": "short"}).status_code == 400
    assert admin.post("/admin/users/999/active", {"active": "false"}).status_code == 404


@req("FR-22")
def test_backup_button(admin, settings):
    page = admin.post("/admin/backup").text
    assert "The backup is made and checked" in page
    assert len(list(settings.backup_dir.glob("parts_*.db"))) == 1


@req("FR-21")
def test_system_page(admin):
    page = admin.get("/admin/system").text
    assert "3 of 3" in page and "all ready" in page and "Who changed what" in page
