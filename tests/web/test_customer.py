"""What a customer does: search by photo and text, read the answer, browse, give feedback."""
import io

import pytest
from PIL import Image

from .conftest import one, png, rows

req = pytest.mark.req


def send(client, photo, **form):
    return client.post("/search/photo", files={"photo": ("part.png", photo, "image/png")}, data=form)


# ---------------------------------------------------------------- photo
@req("FR-01", "FR-08")
def test_photo_of_a_known_type_gives_the_type_and_parts(client):
    page = send(client, png("BATTERY", 0.95))
    assert page.status_code == 200
    assert "Looks like" in page.text and "<h1 id=\"answer-title\">Battery</h1>" in page.text
    assert "H6-AGM-94R" in page.text and "8016-103" in page.text                 # parts of this type
    assert page.text.index("H6-AGM-94R") < page.text.index("8016-103")           # most ratings first
    assert "0.950" in page.text and "a photo needs 0.650 or more" in page.text  # why this answer


@req("FR-01", "FR-07")
def test_between_the_two_limits_the_page_says_probably(client, db):
    page = send(client, png("BATTERY", 0.72))
    assert '<p class="tag">Probably</p>' in page.text and "Looks like" not in page.text
    assert "Please compare your part with the pictures below" in page.text and "H6-AGM-94R" in page.text
    assert rows(db, "SELECT status, route, threshold FROM search") == [
        {"status": "MATCH", "route": "image, not sure", "threshold": 0.65}]


@req("FR-01", "FR-07")
def test_unknown_part_gives_no_match_and_not_a_guess(client, db):
    page = send(client, png("BATTERY", 0.60))
    assert "No match" in page.text and "we do not guess" in page.text
    assert "8016-103" not in page.text
    assert one(db, "SELECT status FROM search") == "NO MATCH"


@req("FR-07")
def test_dark_photo_gets_advice(client):
    page = send(client, png("BATTERY", 0.5, colour=(15, 15, 15)))
    assert "The photo is dark: add light" in page.text


@req("FR-03")
def test_number_on_the_label_beats_the_look(client):
    page = send(client, png("STARTER", 0.70, ["FRAM", "PH4967"]), read_label="1")
    assert "Exact part number" in page.text and "<h1 id=\"answer-title\">PH4967</h1>" in page.text
    assert "It is an oil filter" in page.text


@req("FR-03", "FR-12")
def test_label_and_look_do_not_agree_goes_to_the_review_list(client, db):
    # the photo clearly shows a starter, but the number on the label is an oil filter
    page = send(client, png("STARTER", 0.95, ["PH4967"]), read_label="1").text
    assert "<h1 id=\"answer-title\">PH4967</h1>" in page and "the label and the photo do not fully agree" in page
    assert rows(db, "SELECT reason, status FROM review_task") == [{"reason": "flagged by the system", "status": "open"}]


@req("FR-03", "FR-05")
def test_one_misread_character_needs_the_photo_to_agree(client):
    label = ["90915-YZZD3"]                                                  # the shop has 90915-YZZD2, an oil filter
    page = send(client, png("OIL FILTER", 0.60, label), read_label="1").text
    assert "Did you mean this one?" in page and "90915-YZZD2" in page
    page = send(client, png("STARTER", 0.60, label), read_label="1").text
    assert "No match" in page and "Numbers that look similar" in page


@req("FR-03", "FR-07")
def test_words_on_the_label_help_a_photo_that_is_not_clear(client, db):
    """No part number on the label, but its words mean the same part type as the look."""
    label = ["ACDelco", "AGM Car Battery"]
    page = send(client, png("BATTERY", 0.60, label), read_label="1").text
    assert '<p class="tag">Probably</p>' in page and "<h1 id=\"answer-title\">Battery</h1>" in page
    assert "The words mean the same kind of part as the look" in page and "closest to: <strong>Battery</strong>" in page
    assert page.index("H6-AGM-94R") < page.index("8016-103")                 # the part with these words comes first
    assert "No match" in send(client, png("STARTER", 0.60, label), read_label="1").text      # the look disagrees
    assert "No match" in send(client, png("BATTERY", 0.60, label)).text                      # the label is not read
    assert rows(db, "SELECT DISTINCT route FROM search ORDER BY 1") == [{"route": "label words + image"}, {"route": "none"}]


@req("FR-01")
def test_the_parts_that_look_most_alike_come_first(service, db):
    """The vector of the catalogue photo of each part decides the order; without one the ratings do."""
    from backend.fake_engines import test_photo
    from backend.repositories import Gallery
    photo, numbers = test_photo("BATTERY", 0.95), lambda r: [one(db, "SELECT part_number FROM part WHERE part_id = ?", i) for i in r.part_ids]
    assert numbers(service.by_photo(photo)) == ["H6-AGM-94R", "8016-103"]
    embed = service.engines.photo.embed
    with db.writing() as conn:
        Gallery(conn).save_part_photo_vectors("fake", [
            (one(db, "SELECT part_id FROM part WHERE part_number = '8016-103'"), embed(photo)),
            (one(db, "SELECT part_id FROM part WHERE part_number = 'H6-AGM-94R'"), embed(test_photo("BATTERY", 0.5)))])
    assert numbers(service.by_photo(photo)) == ["8016-103", "H6-AGM-94R"]
    with_number = service.by_photo(test_photo("BATTERY", 0.95, ["H6-AGM-94R"]))
    assert numbers(with_number) == ["H6-AGM-94R", "8016-103"]                # a number that was read stays first


@req("FR-03")
def test_badly_read_text_is_not_used_and_not_shown(client):
    page = send(client, png("BATTERY", 0.95, ["FRAM", "?PH4967"]), read_label="true")
    assert "FRAM" in page.text and "PH4967" not in page.text
    assert "Looks like" in page.text


@req("FR-03")
def test_label_is_not_read_when_the_customer_says_no(client):
    page = send(client, png("STARTER", 0.95, ["PH4967"]))
    assert "<h1 id=\"answer-title\">Starter</h1>" in page.text


@req("FR-02")
def test_box_around_the_part(service):
    """Only what is in the box is searched."""
    from backend.fake_engines import test_photo
    big = Image.new("RGB", (800, 600), (200, 200, 200))
    big.paste(test_photo("SPARK PLUG", 0.9, size=(300, 200)), (100, 50))
    assert service.by_photo(big).status == "NO MATCH"
    found = service.by_photo(big, crop=(100, 50, 400, 250))
    assert (found.status, found.type_code) == ("MATCH", "SPARK PLUG")


def street_photo(conf=0.9, look="SPARK PLUG", yolo="SPARK PLUG", whole=0.4):
    """A big photo with one part in it, and the box that "YOLOv8" draws around that part."""
    from backend.fake_engines import test_photo
    big = test_photo("BATTERY", whole, size=(800, 600), found={"type": yolo, "conf": conf, "box": [100, 50, 300, 250]})
    big.paste(test_photo(look, 0.9, size=(200, 200)), (100, 50))
    return big


@req("FR-02")
def test_yolo_finds_the_part_in_a_photo_of_a_whole_car(client, db):
    out = io.BytesIO()
    street_photo().save(out, "PNG")
    page = send(client, out.getvalue()).text
    assert "<h1 id=\"answer-title\">Spark plug</h1>" in page and "We found this in your photo: <strong>Spark plug</strong> (90% sure)" in page
    assert '<p class="tag">Probably</p>' in page                              # a crop is never a sure answer
    x, y, w, h = page.split('data-box="')[1].split('"')[0].split(",")
    assert [round(float(v), 4) for v in (x, y, w, h)] == [0.125, 0.0833, 0.25, 0.3333]     # the page shows the box
    assert one(db, "SELECT is_used FROM search_found_part") == 1


@req("FR-02")
def test_the_whole_photo_is_searched_when_the_look_of_the_crop_does_not_agree(service, db):
    found = service.by_photo(street_photo(yolo="STARTER"))                      # YOLOv8: a starter, CLIP: a spark plug
    assert found.status == "NO MATCH" and found.found["used"] is False
    assert one(db, "SELECT is_used FROM search_found_part") == 0
    close_up = service.by_photo(street_photo(look="BATTERY", yolo="BATTERY", whole=0.95))   # the whole photo is clearer
    assert close_up.type_code == "BATTERY" and close_up.found["used"] is False


@req("FR-02")
def test_a_part_that_the_shop_does_not_sell_is_not_cut_out(service):
    found = service.by_photo(street_photo(yolo="SIDE MIRROR"))
    assert found.found is None and found.status == "NO MATCH"


@req("FR-02")
def test_the_box_of_the_customer_comes_before_yolo(service):
    found = service.by_photo(street_photo(yolo="STARTER"), crop=(100, 50, 300, 250))
    assert found.found is None and found.type_code == "SPARK PLUG"


@req("FR-02")
def test_box_sent_by_the_page(client):
    page = send(client, png("SPARK PLUG", 0.9), crop="0.5,0.5,0.4,0.4")      # the box leaves the marked corner out
    assert "No match" in page.text


@pytest.mark.parametrize("data, words", [
    (b"", "choose a photo"), (b"not a photo at all", "could not open"), (b"\x89PNG\r\n\x1a\n broken", "could not open")])
@req("FR-01", "NFR-08")
def test_bad_files_get_a_clear_message(client, data, words):
    page = send(client, data)
    assert page.status_code == 400 and words in page.text and "Find this part" in page.text


@req("FR-01")
def test_phone_photo_formats(client):
    image = Image.new("RGB", (400, 300), (90, 120, 90))
    for kind in ("JPEG", "WEBP", "PNG"):
        out = io.BytesIO()
        image.save(out, kind)
        assert send(client, out.getvalue()).status_code == 200, kind


# ---------------------------------------------------------------- text
@pytest.mark.parametrize("text", ["PH4967", "ph 4967", "PH-4967", "I need PH4967 please", "0986424720", "0 986 424 720"])
@req("FR-04")
def test_part_number_in_any_writing(client, text):
    page = client.get("/search/text", params={"q": text})
    assert "Exact part number" in page.text
    assert ("PH4967" if "4967" in text else "0 986 424 720") in page.text


@req("FR-04", "FR-05")
def test_letter_o_and_zero_count_as_the_same(client):
    assert "<h1 id=\"answer-title\">BKR6EIX</h1>" in client.get("/search/text?q=8KR6E1X").text


@req("FR-05")
def test_one_wrong_character_asks_did_you_mean(client):
    page = client.get("/search/text?q=90915-YZZD3").text                     # the shop has 90915-YZZD2
    assert "Did you mean this one?" in page and "90915-YZZD2" in page


@req("FR-05", "FR-07")
def test_short_wrong_number_is_only_a_hint(client, db):
    page = client.get("/search/text?q=PH4968").text                          # too short to be sure
    assert "No match" in page and "Numbers that look similar" in page and "PH4967" in page
    assert one(db, "SELECT is_hint FROM search_part ORDER BY rank LIMIT 1") == 1


@pytest.mark.parametrize("text, title", [
    ("car battery", "Battery"), ("Brake Pads", "Brake pad"), ("filtre à huile", "Oil filter"),
    ("plaquettes de frein", "Brake pad"), ("alternator", "Alternator")])
@req("FR-06")
def test_known_names_in_english_and_french(client, text, title):
    page = client.get("/search/text", params={"q": text}).text
    assert f"<h1 id=\"answer-title\">{title}</h1>" in page


@req("FR-06")
def test_words_are_compared_by_meaning(client):
    # the stand-in text model calls texts similar when they share words
    page = client.get("/search/text", params={"q": "Brake Pad Ceramic Front Brake Pad Set TRQ"}).text
    assert "TRQ-1042" in page and "No match" not in page


@pytest.mark.parametrize("text", ["banana", "washing machine", "XQ-99999-ZZ"])
@req("FR-07")
def test_things_the_shop_does_not_have(client, text):
    assert "No match" in client.get("/search/text", params={"q": text}).text


@pytest.mark.parametrize("text", ["", "   ", "?!", "🚗"])
@req("FR-04", "NFR-08")
def test_empty_text(client, text):
    page = client.get("/search/text", params={"q": text})
    assert page.status_code == 400 and "Please type a part number" in page.text


@req("FR-04", "NFR-08")
def test_very_long_text_is_cut_and_does_not_crash(client):
    assert client.get("/search/text", params={"q": "brake " * 60}).status_code == 200
    assert client.get("/search/text", params={"q": "x" * 401}).status_code == 400


# ---------------------------------------------------------------- the catalogue
@req("FR-09")
def test_part_page_shows_the_details(client, db):
    number = one(db, "SELECT part_id FROM part WHERE part_number = 'PH4967'")
    page = client.get(f"/parts/{number}").text
    for bit in ("PH4967", "FRAM", "$4.14", "12 in stock", "Toyota Corolla, 2003 to 2008", "Toyota Matrix", "9,000 ratings",
                "PH7317"):
        assert bit in page, bit


@req("FR-09")
def test_stock_words(client, db):
    ids = {r["part_number"]: r["part_id"] for r in rows(db, "SELECT part_id, part_number FROM part")}
    assert "Out of stock" in client.get(f"/parts/{ids['PH7317']}").text
    assert "Ask the shop for stock" in client.get(f"/parts/{ids['90915-YZZD2']}").text


@req("FR-10")
def test_browse_filter_and_words(client):
    assert "14 parts" in client.get("/parts").text
    page = client.get("/parts", params={"type": "BRAKE PAD"}).text
    assert "3 parts" in page and "TRQ-1042" in page and "PH4967" not in page
    assert "1 part<" in client.get("/parts", params={"q": "ceramic brake"}).text
    assert "BKR6EIX" in client.get("/parts", params={"q": "bkr6"}).text       # the start of a number
    assert "2 parts" in client.get("/parts", params={"brand": "Bosch"}).text
    assert "Nothing found" in client.get("/parts", params={"q": "submarine"}).text


@req("FR-10")
def test_pages_of_the_catalogue(client, db):
    from backend.repositories import Parts
    with db.writing() as conn:
        for i in range(30):
            Parts(conn).add({"part_number": f"RIM-{i:04d}", "type_code": "RIM", "name": f"Alloy rim {i}"})
    first, second = client.get("/parts?type=RIM").text, client.get("/parts?type=RIM&page=2").text
    assert "page 1 of 2" in first and "Next page" in first and "Previous page" in second
    assert second.count("class=\"card part-card\"") == 6


@req("FR-09", "NFR-08")
def test_unknown_pages_say_so(client):
    for url in ("/parts/99999", "/search/nothing-here", "/no-such-page"):
        page = client.get(url)
        assert page.status_code == 404 and "Page not found" in page.text, url


@req("FR-09")
def test_a_part_without_a_photo_gets_a_neutral_picture(client):
    r = client.get("/parts/1/photo")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/")


@req("NFR-04")
def test_help_and_home(client):
    assert "How to take a good photo" in client.get("/help").text
    home = client.get("/").text
    assert "14 parts of 9 types" in home and "Carburetor" not in home       # only types the shop has


# ---------------------------------------------------------------- feedback
@req("FR-11", "FR-12")
def test_wrong_answer_goes_to_the_staff_and_can_be_corrected(client, db):
    url = str(client.get("/search/text?q=car battery").url)
    page = client.post(f"{url}/feedback", data={"right": "false", "comment": "it is a starter battery cable"})
    assert "The shop staff will look at it" in page.text
    assert rows(db, "SELECT reason, status FROM review_task") == [{"reason": "customer says wrong", "status": "open"}]
    client.post(f"{url}/feedback", data={"right": "true"})
    assert rows(db, "SELECT is_right, comment FROM feedback") == [{"is_right": 1, "comment": ""}]


@req("FR-11")
def test_feedback_for_a_search_that_does_not_exist(client):
    assert client.post("/search/nope/feedback", data={"right": "true"}).status_code == 404
